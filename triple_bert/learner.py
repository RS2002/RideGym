"""Local matching TD pretraining and Gaussian Perturb-and-MAP fine-tuning."""

from copy import deepcopy
from dataclasses import dataclass
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .matching import project_legal_noise, solve_matching
from .replay import Replay, label_episode

RIDGE = 10.0
LATENT_STD = 0.085
LATENT_PAIRS = 4
EDGE_PAIRS = 1
STATES = 8


@dataclass
class TrainConfig:
    gamma: float = 0.99
    grad_clip: float = 1.0
    pretrain_lr: float = 0.0005
    pretrain_tau: float = 0.005
    pretrain_batch_size: int = 8
    pretrain_capacity: int = 512
    warmup_steps: int = 120
    pretrain_noise_coef: float = 1.0
    pretrain_noise_floor: float = 0.001
    pretrain_temperature_min: float = 0.001
    pretrain_temperature_start: float = 1.0
    pretrain_temperature_decay: float = 0.9998
    map_mask_ratio: float = 0.15
    critic_lr: float = 0.0001
    bert_lr: float = 0.0001
    qk_lr: float = 0.00003
    latent_lr: float = 0.009
    tau: float = 0.02
    finetune_capacity: int = 64
    finetune_batch_size: int = 4
    critic_interval: int = 6
    warmup_episodes: int = 2
    global_reward_scale: float = 0.01
    exploration_std: float = 0.05

    def __post_init__(self):
        if not 0 <= self.gamma <= 1 or not 0 <= self.map_mask_ratio <= 1:
            raise ValueError("gamma and map_mask_ratio must be in [0,1]")
        if not 0 < self.tau <= 1 or not 0 < self.pretrain_tau <= 1:
            raise ValueError("Target interpolation must be in (0,1]")
        if (
            min(
                self.critic_interval,
                self.pretrain_batch_size,
                self.finetune_batch_size,
                self.finetune_capacity,
                self.warmup_steps,
                self.warmup_episodes,
            )
            < 1
        ):
            raise ValueError("Replay sizes, update interval and warmup must be positive")
        if self.pretrain_capacity < self.warmup_steps or self.exploration_std <= 0:
            raise ValueError("Insufficient replay capacity or invalid exploration scale")


@torch.no_grad()
def fit_readout(model, rows, device):
    # Center within each dispatch, fitting variations in full realized returns
    # across vehicles. Only the training-sample mean feature is removed at inference.
    gram, cross, total = {}, {}, {}
    for row in rows:
        output = model.context(row.state.tensors(device))
        action = torch.from_numpy(row.action).to(device)
        g = torch.from_numpy(row.discounted_driver_returns).double()
        for head, _, x in model.tokens(output, action):
            x = x.cpu().double()
            centered = x - x.mean(0)
            gram[head] = gram.get(head, 0.0) + centered.T @ centered
            cross[head] = cross.get(head, 0.0) + centered.T @ (g - g.mean())
            total[head] = total.get(head, 0.0) + x.mean(0)
    for head in gram:
        weight = torch.linalg.solve(gram[head] + RIDGE * torch.eye(len(head.credit)), cross[head])
        head.credit.copy_(weight)
        head.center.copy_(total[head] / len(rows))


class Learner:
    def __init__(self, model, cfg, seed, finetune):
        self.model = model
        self.cfg = cfg
        self.device = model.dummy_trip.device
        self.target = deepcopy(model).eval().requires_grad_(False)
        self.actor_updates = self.critic_updates = self.pretrain_updates = 0
        capacity = cfg.finetune_capacity if finetune else cfg.pretrain_capacity
        self.replay = Replay(capacity, seed)
        if not finetune:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.pretrain_lr)
            return
        self.optimizer = torch.optim.Adam(
            [*model.critic1.parameters(), *model.critic2.parameters()], lr=cfg.critic_lr
        )
        self.actor_optimizer = torch.optim.Adam(
            [
                dict(params=model.state_out.parameters(), lr=cfg.latent_lr),
                dict(params=model.qk.parameters(), lr=cfg.qk_lr),
                dict(
                    params=[
                        *model.actor_bert.parameters(),
                        model.vehicle_cls,
                        model.trip_cls,
                        model.state_tokens,
                        *model.entity_out.parameters(),
                    ],
                    lr=cfg.bert_lr,
                ),
            ],
            betas=(0.8, 0.95),
        )

    def _step(self, optimizer):
        params = [p for group in optimizer.param_groups for p in group["params"]]
        norm = nn.utils.clip_grad_norm_(params, self.cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        return float(norm)

    @torch.no_grad()
    def _soft_update(self, critic=None):
        tau = self.cfg.pretrain_tau if critic is None else self.cfg.tau
        for (name, online), target in zip(self.model.named_parameters(), self.target.parameters()):
            if critic is None or name.startswith(("critic1.", "critic2.")) == critic:
                target.mul_(1 - tau).add_(online, alpha=tau)

    @torch.no_grad()
    def _local_targets(self, row):
        value = torch.as_tensor(row.rewards, device=self.device).clone()
        if row.done:
            return value
        inputs = row.next_state.tensors(self.device)
        online = self.model.local_q(inputs)
        action = solve_matching(online.cpu().numpy(), row.next_state.legal)
        target = self.target.local_q(inputs)
        selected = target[
            torch.arange(len(action), device=self.device),
            torch.as_tensor(action, device=self.device),
        ]
        # Match continuation by vehicle ID, including private dummy decisions.
        lookup = {d: i for i, d in enumerate(row.next_state.driver_ids)}
        current = [i for i, d in enumerate(row.state.driver_ids) if d in lookup]
        following = [lookup[row.state.driver_ids[i]] for i in current]
        value[current] += self.cfg.gamma * selected[following]
        return value

    def pretrain_step(self, transition):
        self.replay.items.append(transition)
        if len(self.replay.items) < self.cfg.warmup_steps:
            return None
        batch = self.replay.sample(self.cfg.pretrain_batch_size)
        count = sum(len(row.action) for row in batch)
        self.optimizer.zero_grad(set_to_none=True)
        td_loss = 0.0
        for row in batch:
            scores = self.model.local_q(row.state.tensors(self.device))
            chosen = scores[
                torch.arange(len(row.action), device=self.device),
                torch.as_tensor(row.action, device=self.device),
            ]
            loss = F.smooth_l1_loss(chosen, self._local_targets(row), reduction="sum") / count
            loss.backward()
            td_loss += float(loss.detach())
        current = torch.as_tensor(
            np.stack([r.state.global_map for r in batch[:4]]), device=self.device
        )
        successor = torch.as_tensor(
            np.stack([r.next_state.global_map for r in batch[:4]]), device=self.device
        )
        map_loss, _ = self.model.map_loss(current, successor, self.cfg.map_mask_ratio)
        map_loss.backward()
        self._step(self.optimizer)
        self.pretrain_updates += 1
        self._soft_update()
        return td_loss + float(map_loss.detach())

    def critic_step(self, warmup):
        self.model.eval()
        self.model.critic1.train()
        self.model.critic2.train()
        self.optimizer.zero_grad(set_to_none=True)
        batch = self.replay.sample(self.cfg.finetune_batch_size)
        total = 0.0
        for row in batch:
            with torch.no_grad():
                out = self.model.context(row.state.tensors(self.device))
            action = torch.as_tensor(row.action, device=self.device)
            q1, q2 = self.model.q_values(out, action)
            target = q1.new_tensor(row.discounted_return) if warmup else self._central_target(row)
            loss = (F.mse_loss(q1, target) + F.mse_loss(q2, target)) / len(batch)
            loss.backward()
            total += float(loss.detach())
        self._step(self.optimizer)
        self.critic_updates += 1
        self._soft_update(critic=True)
        return total

    def finetune_episode(self, trajectory, epoch, reward):
        cfg = self.cfg
        rows = label_episode(trajectory, cfg.gamma, cfg.global_reward_scale)
        if epoch == 1:
            self.model.mean_rate = self.target.mean_rate = (
                reward * cfg.global_reward_scale / len(rows)
            )
        self.model.eval()
        fit_readout(self.model, rows[2::5] or rows, self.device)
        for head, target in [
            (self.model.critic1, self.target.critic1),
            (self.model.critic2, self.target.critic2),
        ]:
            target.credit.copy_(head.credit)
            target.center.copy_(head.center)
        losses = []
        warmup = epoch <= cfg.warmup_episodes
        for step, row in enumerate(rows, 1):
            self.replay.items.append(row)
            if not warmup and step % cfg.critic_interval == 0:
                losses.append(self.critic_step(False))
        metrics = {}
        if warmup:
            for _ in range(max(1, len(rows) // cfg.critic_interval)):
                losses.append(self.critic_step(True))
            if epoch == cfg.warmup_episodes:
                self.target.load_state_dict(self.model.state_dict())
        else:
            if not losses:
                losses.append(self.critic_step(False))
            metrics = self.actor_step(rows)
        return {"critic_loss": mean(losses), **metrics}

    @torch.no_grad()
    def _central_target(self, row):
        reward = torch.tensor(
            float(row.rewards.sum()) * self.cfg.global_reward_scale, device=self.device
        )
        if row.done:
            return reward
        out = self.target.context(row.next_state.tensors(self.device))
        z = out.mean + LATENT_STD * torch.randn_like(out.mean)
        scores = self.target.scores(out, z)
        noise = project_legal_noise(self.cfg.exploration_std * torch.randn_like(scores), out.legal)
        noisy_scores = scores + noise
        action = solve_matching(noisy_scores.cpu().numpy(), row.next_state.legal)
        q1, q2 = self.target.q_values(out, torch.from_numpy(action).to(self.device))
        return reward + self.cfg.gamma * torch.minimum(q1, q2)

    @torch.no_grad()
    def gap(self, out, plus, minus):
        legal = out.legal.cpu().numpy()
        actions = []
        for scores in (plus, minus):
            action = solve_matching(scores.cpu().numpy(), legal)
            actions.append(torch.from_numpy(action).to(self.device))
        q = [self.model.q_values(out, a) for a in actions]
        return q[0][0] - q[1][0], q[0][1] - q[1][1], int((actions[0] != actions[1]).sum())

    def actor_step(self, traj):
        self.model.eval()
        self.actor_optimizer.zero_grad(set_to_none=True)
        changes, gaps, agree = [], [], []
        count = min(STATES, len(traj))
        for t in torch.randperm(len(traj))[:count].tolist():
            out = self.model.context(traj[t].state.tensors(self.device))
            # Two conditional score identities. For the latent derivative hold
            # edge noise fixed. For the utility derivative hold the latent fixed.
            derivative = torch.zeros_like(out.mean)
            sigma = self.cfg.exploration_std
            with torch.no_grad():
                for _ in range(LATENT_PAIRS):
                    eps = torch.randn_like(out.mean)
                    plus = self.model.scores(out, out.mean + LATENT_STD * eps)
                    minus = self.model.scores(out, out.mean - LATENT_STD * eps)
                    noise = project_legal_noise(torch.randn_like(plus) * sigma, out.legal)
                    d, other, n = self.gap(out, plus + noise, minus + noise)
                    derivative += d * eps / (2 * LATENT_PAIRS * LATENT_STD)
                    changes.append(n)
                    gaps.append(abs(float(d)))
                    agree.append(float(d * other > 0))
            objective = (out.mean * derivative).sum()
            for _ in range(EDGE_PAIRS):
                z = out.mean.detach() + LATENT_STD * torch.randn_like(out.mean)
                u = self.model.scores(out, z)
                noise = project_legal_noise(torch.randn_like(u) * sigma, out.legal)
                d, _, _ = self.gap(out, u.detach() + noise, u.detach() - noise)
                objective = objective + d * (
                    u.masked_fill(~F.pad(out.legal, (0, 1), value=True), 0) * noise
                ).sum() / (2 * EDGE_PAIRS * sigma**2)
            (-objective * self.cfg.gamma**t / count).backward()
        grad = self._step(self.actor_optimizer)
        self.actor_updates += 1
        self._soft_update(critic=False)
        return dict(
            actor_grad=grad,
            changed=float(np.mean(changes)),
            pair_abs_q=float(np.mean(gaps)),
            agreement=float(np.mean(agree)),
            state_norm=float(self.model.state_out.weight.detach().norm()),
        )
