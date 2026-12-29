"""Route-conditioned scoring, dispatch and fleet updates for OSPO and KFPO.

The last column is each driver's private idle action. Matching uses logits,
probabilities or probabilities with a per-row adjustment. Sampling uses
independent proposals or sequential draws without replacement.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark.config import make_benchmark_env
from iddqn.encode import encode_state
from kfpo.features import make_encoder
from kfpo.kfpo_actor import resolve_conflicts
from kfpo.kfpo_model import Sequence_Classifier
from triple_bert.matching import solve_matching
from triple_bert.routes import route_features

MODES = ("logit", "probability", "sample", "sequential", "adaptive")


class RoutePolicy(nn.Module):
    """Score real pairs and idle actions with the same network."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, 16), nn.Tanh(), nn.Linear(16, 1, bias=False))
        nn.init.zeros_(self.net[-1].weight)

    def logits(self, features):
        return self.net(features).squeeze(-1)

    def forward(self, features):
        raw = self.logits(features)
        return raw, raw.new_tensor(1.0)


class ScaleRoute(RoutePolicy):
    """Learn one positive inverse temperature per fleet decision."""

    def __init__(self, activation="softplus"):
        super().__init__()
        if activation not in ("softplus", "tanh_plus_1"):
            raise ValueError(f"Unknown scale activation: {activation}")
        self.activation = activation
        self.net.requires_grad_(False)
        self.controller = Sequence_Classifier(1, 16, 16, 4)
        # Start at unit scale so that fine-tuning reproduces the parent policy.
        last = self.controller.classifier.layers[-1]
        nn.init.zeros_(last.weight)
        bias = math.log(math.expm1(1.0)) if activation == "softplus" else 0.0
        nn.init.constant_(last.bias, bias)

    def scale(self, hidden):
        real = hidden[:, :-1, :]
        if not real.numel():
            # Preserve a zero gradient for a fleet with only idle actions.
            return 1.0 + 0.0 * self.controller.classifier.layers[-1].bias.squeeze()
        value = self.controller(real.reshape(1, -1, 16)).squeeze()
        scale = F.softplus(value) if self.activation == "softplus" else 1 + value.tanh()
        return scale.clamp_min(torch.finfo(scale.dtype).tiny)

    def forward(self, features):
        hidden = self.net[:2](features)
        raw = self.net[2](hidden).squeeze(-1)
        return raw, self.scale(hidden)


@dataclass
class Step:
    """Keep compact inputs and the exact action masks needed to replay a decision."""

    routes: np.ndarray
    fleet: np.ndarray
    requests: np.ndarray
    legal: np.ndarray
    adaptive: bool = False
    cols: Optional[np.ndarray] = None
    resolved: Optional[np.ndarray] = None
    old: Optional[torch.Tensor] = None
    rewards: Optional[torch.Tensor] = None

    def features(self):
        n, width = self.legal.shape
        pairs = np.zeros((n, width, 9), dtype=np.float32)
        pairs[:, :, :2] = self.routes  # extra service time and signed detour
        pairs[:, :, 2:6] = self.fleet[:, None, :]  # free seats, onboard, committed, time
        pairs[:, :-1, 6:8] = self.requests[None, :, :]  # party size and wait
        pairs[:, -1, -1] = 1
        return torch.from_numpy(pairs)


def degree_scale(legal):
    """Scale each row by its relative candidate count, including the private idle."""
    count = legal.sum(axis=1, keepdims=True)
    return torch.as_tensor(count, dtype=torch.float32) / count.max()


def probabilities(model, step, temp):
    raw, scale = model(step.features())
    multiplier = scale / temp
    if step.adaptive:
        multiplier = multiplier * degree_scale(step.legal)
    logits = (raw * multiplier).masked_fill(~torch.from_numpy(step.legal), -torch.inf)
    return raw, scale, logits.log_softmax(-1)


def sequential(raw, temp, legal, rng):
    """Sample rows in random order, recording each conditional set for replay."""
    if raw.shape != legal.shape or legal.ndim != 2 or not legal.shape[1]:
        raise ValueError("Expected matching [vehicles, orders + 1] shapes")
    if legal.dtype != np.bool_ or not legal[:, -1].all():
        raise ValueError("Expected a boolean mask with every private idle available")
    if not math.isfinite(temp) or temp <= 0:
        raise ValueError("Temperature must be positive and finite")
    n, width = legal.shape
    order = rng.permutation(n)
    # Gumbel-max on the remaining orders draws from the conditional softmax.
    scores = rng.gumbel(scale=temp, size=legal.shape)
    scores += raw.detach().numpy()
    available = np.ones(width, dtype=bool)
    conditional = legal.copy()
    cols = np.empty(n, dtype=np.int64)
    for i in order:
        conditional[i] &= available
        scores[i, ~conditional[i]] = -np.inf
        j = scores[i].argmax()
        cols[i] = j
        if j < width - 1:
            available[j] = False
    return cols, conditional


def decode(mode, step, raw, logp, rng):
    """Return proposals and assignments. A lost proposal is recorded as -1."""
    n, width = step.legal.shape
    m = width - 1
    if mode == "sample":
        cdf = np.cumsum(logp.double().exp().numpy(), axis=1)
        draw = rng.random((n, 1)) * cdf[:, -1:]
        cols = np.minimum((cdf <= draw).sum(1), m)
        return cols, resolve_conflicts(cols, step.legal, n_real=m, rng=rng)

    scores = raw.numpy() if mode == "logit" else logp.exp().numpy()
    match = solve_matching(scores, step.legal[:, :m])
    cols = np.where(match < 0, m, match)
    return cols, cols


class Dispatch:
    """Use the same decoder for rollout collection and benchmark inference."""

    def __init__(self, cfg, model, mode, temp, action_seed):
        if mode not in MODES:
            raise ValueError(f"Unknown route decoder: {mode}")
        if not math.isfinite(temp) or temp <= 0:
            raise ValueError("Temperature must be positive and finite")
        if not cfg.allow_idle:
            raise ValueError("Route dispatch requires allow_idle=True")
        self.cfg = cfg
        self.model = model.eval()
        self.mode = mode
        self.temp = temp
        self.action_seed = action_seed

    def bind_env(self, env):
        self.env = env
        self.encoder = make_encoder(self.cfg, env.network)
        self.rng = np.random.default_rng(self.action_seed)
        self.counts = Counter()
        self.last_assignment_distances = {}

    def _encode(self, obs):
        cfg = self.cfg
        view, drivers, orders = encode_state(
            obs,
            self.encoder,
            pickup_distance_threshold=cfg.pickup_distance_threshold,
            distance_fn=(
                self.env.network.distance if cfg.pickup_distance_metric == "network" else None
            ),
            coord_to_km=self.encoder.cfg.coord_to_km,
            network_distance_is_metres=cfg.network_kind in ("osmnx", "nyc"),
        )
        legal = view.legal_mask
        if cfg.order_timeout is not None:
            pending = obs[drivers[0]]["pending_orders"]
            active = np.array([o["waiting_time"] <= cfg.order_timeout for o in pending], bool)
            legal &= active[None, :]
        state = SimpleNamespace(driver_ids=drivers, order_ids=orders, legal=legal)
        step = Step(
            routes=route_features(self.env, state),
            fleet=view.driver_feats[:, 6:10].copy(),
            requests=view.order_feats[:, 4:6].copy(),
            legal=np.column_stack((legal, np.ones(len(drivers), bool))),
            adaptive=self.mode == "adaptive",
        )
        return step, drivers, orders

    @torch.no_grad()
    def decide(self, obs):
        step, drivers, orders = self._encode(obs)
        raw, scale, logp = probabilities(self.model, step, self.temp)
        if self.mode == "sequential":
            step.cols, step.legal = sequential(raw, self.temp / float(scale), step.legal, self.rng)
            step.resolved = step.cols
            logits = raw * (scale / self.temp)
            logp = logits.masked_fill(~torch.from_numpy(step.legal), -torch.inf).log_softmax(-1)
        else:
            step.cols, step.resolved = decode(self.mode, step, raw, logp, self.rng)
        step.old = logp[torch.arange(len(drivers)), torch.from_numpy(step.cols)]
        if not torch.isfinite(step.old).all():
            raise ValueError("A selected route action has invalid log probability")

        m = len(orders)
        real = (step.resolved >= 0) & (step.resolved < m)
        eligible = step.legal[:, :m].any(axis=1)
        self.counts.update(
            steps=1,
            proposals=int((step.cols < m).sum()),
            collisions=int((step.resolved < 0).sum()),
            accepted=int(real.sum()),
            active_idle=int(((step.cols == m) & eligible).sum()),
            scale=float(scale),
            eligible=int(eligible.sum()),
        )
        actions = {}
        self.last_assignment_distances = {}
        for driver, col in zip(drivers, step.resolved):
            assigned = []
            if 0 <= col < m:
                order = orders[col]
                assigned.append(order)
                self.last_assignment_distances[order] = self.env.network.distance(
                    self.env.orders[order].origin, obs[driver]["self"]["location"]
                )
            actions[driver] = {"orders": assigned}
        return actions, step

    def act(self, observations):
        return self.decide(observations)[0]


def collect(cfg, model, mode, temp, env_seed):
    """Collect one complete rollout. Vehicle rows must stay aligned through time."""
    env = make_benchmark_env(cfg)
    actor = Dispatch(cfg, model, mode, temp, env_seed + 100000)
    actor.bind_env(env)
    obs, _ = env.reset(seed=env_seed)
    drivers = list(obs)
    steps = []
    score = 0.0
    while True:
        if list(obs) != drivers:
            raise ValueError("Route training requires stable vehicle rows within an episode")
        actions, step = actor.decide(obs)
        obs, rewards, done, _ = env.step(actions)
        step.rewards = torch.tensor([rewards[d] for d in drivers], dtype=torch.float32)
        steps.append(step)
        score += math.fsum(rewards.values())
        if done["__all__"]:
            return steps, score, dict(actor.counts)


def targets(steps, k, gamma=0.99):
    """K includes the next K rewards in addition to the current one."""
    if k < 0 or not steps:
        raise ValueError("Expected a nonempty episode and a nonnegative horizon")
    values = torch.stack([step.rewards.double() for step in steps])
    total = values.clone()
    for lag in range(1, min(k + 1, len(steps))):
        total[:-lag].add_(values[lag:], alpha=gamma**lag)
    return total.float()


def objective(agent, step, returns, temp, tune):
    """Clipped row-probability surrogate with an executed-edge calibration term."""
    raw, scale, logp = probabilities(agent.model, step, temp)
    rows = torch.arange(len(step.cols))
    selected = torch.from_numpy(step.cols)
    executed = torch.from_numpy(step.resolved == step.cols)
    served = executed & (selected < raw.shape[1] - 1)
    log_ratio = (logp[rows, selected] - step.old).masked_fill(~executed, 0.0)
    ratio = log_ratio.exp()
    advantage = torch.zeros_like(returns)
    if served.any():
        advantage[served] = returns[served] - returns[served].mean()
    cfg = agent.cfg
    clipped = ratio.clamp(1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon * cfg.clip_ceil)
    policy = -torch.minimum(ratio * advantage, clipped * advantage)
    kl = log_ratio.expm1() - log_ratio
    # Keep the fleet denominator while excluding proposals lost to conflicts.
    loss = (policy + cfg.kl_coef * kl).mean()
    if not tune:
        # Calibrate the real-idle margin to observed immediate reward for every K.
        margin = raw[rows, selected] - raw[:, -1]
        loss = loss + 2 * ((margin - step.rewards).square() * served).mean()
    elif raw.shape[1] == 1:
        # An empty order pool skips attention. Preserve the optimizer's zero-gradient
        # step on the input projection, including its momentum from previous decisions.
        loss = loss + agent.model.controller.attention.ws1.weight.sum() * 0.0
    metrics = (
        float(kl.detach()[executed].mean()),
        float(advantage.std(unbiased=advantage.numel() > 1)),
        float(scale.detach()),
    )
    return loss, metrics


def update(agent, steps, k, temp, tune):
    """Draw one fleet decision per optimizer step and retain its behavior snapshot."""
    returns = targets(steps, k, agent.cfg.gamma)
    stats = []
    agent.model.train()
    for i in range(agent.cfg.train_iters):
        t = int(agent.rng.permutation(len(steps))[0])
        loss, metrics = objective(agent, steps[t], returns[t], temp, tune)
        if i == 0 and abs(metrics[0]) >= 1e-7:
            raise ValueError("Initial action probabilities disagree with the rollout")
        agent.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(
            agent.model.parameters(), agent.cfg.grad_clip, error_if_nonfinite=True
        )
        agent.optimizer.step()
        agent.scheduler.step()
        stats.append([float(loss.detach()), *metrics, float(norm)])
    fields = ("loss", "kl", "adv_sd", "scale_update", "grad")
    return dict(zip(fields, np.mean(stats, axis=0).tolist()))
