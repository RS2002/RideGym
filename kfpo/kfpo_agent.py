"""KFPO agent: rollout collection, loss, and the two training stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from kfpo.kfpo_buffer import (
    KFPOMinibatch,
    RolloutBuffer,
    build_minibatch,
    draw_batch_indices,
    sample_k,
    score_minibatch,
)


@dataclass
class KFPOConfig:
    """Training settings for K-forward policy optimization."""

    # --- horizons -----------------------------------------------------------
    k_strategy: str = "ospo"  # ospo | grpo | random | fixed:K
    gamma: float = 0.99

    # --- optimisation -------------------------------------------------------
    stage1_lr: float = 5e-4
    stage2_lr: float = 5e-4
    lr_decay: float = 0.998
    batch_rows: int = 256
    train_iters: int = 30  # gradient passes per collected rollout
    clip_epsilon: float = 0.2
    clip_ceil: float = 1.4
    kl_coef: float = 0.5
    kl_guard: float = 0.0
    # Multiplier applied to ``kl_coef`` each time the guard trips, matching
    # ``BETA = BETA * 2``.
    kl_guard_boost: float = 2.0
    converge_rounds: int = 0
    select_metric: str = "train_return"
    # Evaluate every N rounds when ``select_metric="val_greedy"``.
    select_every: int = 5
    # Which val window to score on (start hour, e.g. "18").  One window keeps the
    # cost near one episode; it is a *selection* signal, not a reported number.
    select_hour: str = "18"
    rows_per_epoch: int = 0
    entropy_coef: float = 0.0
    anti_harm_coef: float = 0.1
    dispersion_direction: str = "reward_to_go"
    anchor_coef: float = 0.0
    grad_clip: float = 1.0
    weight_decay: float = 0.0
    hidden: int = 128
    pair_extra_dim: int = 0
    # Stage-two scale activation. tanh_plus_1 constrains the scale to (0, 2).
    a_t_activation: str = "softplus"
    kl_reference: str = "best"

    norm_mode: str = "fleet"
    norm_variant: str = "served_only"
    norm_scope: str = "per_step"  # per_step | whole
    reward_shift: float = 0.0

    lr_min: float = 1e-5
    lr_decay_unit: str = "episode"
    steps_per_episode: int = 30

    # --- rollout ------------------------------------------------------------
    episodes_per_rollout: int = 4
    epsilon_start: float = 1.0
    epsilon_final: float = 0.0005
    epsilon_decay: float = 0.99
    collect_mode: str = "match"
    # Which price the matcher is handed for the decline (dummy) column.  See
    # KFPOActor._dummy_price_vec for the rule definitions.
    dummy_price: str = "excess"
    dummy_price_scale: float = 1.0

    noise_kind: str = "none"
    noise_coef: float = 1.0
    scale_floor: float = 0.001
    noise_normalize_pool: bool = True
    # Include the idle column in the scale statistic, as iddqn pools q_dummy.
    # Left switchable because KFPO's dummy is a learned action, not padding.
    noise_include_dummy: bool = True
    # Independent amplitude schedule.  "none" preserves historical noise;
    # "linear" reaches noise_final_ratio at this fraction of the episode budget.
    noise_decay_mode: str = "none"  # none | linear
    noise_anneal_frac: float = 0.5
    noise_final_ratio: float = 0.0
    noise_total_episodes: int = 0  # filled by the trainer from the run budget
    temp_start: float = 1.0
    temp_mode: str = "exponential"  # "exponential" | "linear"
    temp_decay: float = 0.99
    temp_decay_steps: int = 10_000
    temp_total_episodes: int = 0
    temp_anneal_frac: float = 0.0
    K_sample_unit: str = "episode"
    K_random_law: str = "mixed"
    K_endpoint_frac: float = 0.10

    seed: int = 0
    device: str = "cpu"


def kfpo_loss(
    model: nn.Module,
    batch: KFPOMinibatch,
    cfg: KFPOConfig,
    best_model: Optional[nn.Module] = None,
) -> Dict[str, torch.Tensor]:
    """One KFPO gradient step's loss and diagnostics."""

    new_logp, entropy = score_minibatch(model, batch, compute_entropy=cfg.entropy_coef != 0.0)
    old_logp = torch.log(batch.old_probs.clamp_min(1e-12))
    log_ratio = new_logp - old_logp
    ratio = torch.exp(log_ratio)

    adv = batch.advantages

    if batch.dispersion_delta is not None and cfg.anti_harm_coef != 0.0:
        d_delta = batch.dispersion_delta
        adv = adv - cfg.anti_harm_coef * d_delta
        anti_harm = (cfg.anti_harm_coef * d_delta).abs().mean()
    else:
        anti_harm = batch.advantages.new_zeros(())

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon * cfg.clip_ceil) * adv
    policy_loss = -torch.min(surr1, surr2)

    # KL reference is the best snapshot by default.
    if best_model is not None:
        with torch.no_grad():
            best_logp, _ = score_minibatch(best_model, batch)
        kl = (torch.exp(new_logp - best_logp) - 1.0) - (new_logp - best_logp)
    else:
        kl = torch.zeros_like(new_logp)

    anchor = log_ratio**2

    w = batch.weights
    w = w / w.sum().clamp_min(1e-12) * w.numel()

    loss_policy = (w * policy_loss).mean()
    loss_kl = (w * kl).mean()
    loss_anchor = (w * anchor).mean()

    loss = (
        loss_policy
        + cfg.kl_coef * loss_kl
        + cfg.anchor_coef * loss_anchor
        - cfg.entropy_coef * entropy
    )

    clip_frac = (
        ((ratio < 1.0 - cfg.clip_epsilon) | (ratio > 1.0 + cfg.clip_epsilon * cfg.clip_ceil))
        .float()
        .mean()
    )

    return {
        "loss": loss,
        "policy_loss": loss_policy.detach(),
        "kl_raw": kl.mean().detach(),
        "kl": loss_kl.detach(),
        "entropy": entropy.detach(),
        "anchor": loss_anchor.detach(),
        "clip_frac": clip_frac.detach(),
        "anti_harm": anti_harm.detach(),
    }


def make_lr_scheduler(
    optimizer: torch.optim.Optimizer, cfg: "KFPOConfig", base_lr: float
) -> torch.optim.lr_scheduler.LambdaLR:
    """Exponential decay with a floor, ticking once per gradient step."""

    if base_lr <= 0:
        raise ValueError("base_lr must be positive; got %r" % (base_lr,))
    if cfg.lr_decay_unit not in ("episode", "step"):
        raise ValueError("lr_decay_unit must be 'episode' or 'step'; got %r" % (cfg.lr_decay_unit,))
    if cfg.lr_decay <= 0:
        raise ValueError("lr_decay must be positive; got %r" % (cfg.lr_decay,))

    if cfg.lr_decay_unit == "episode":
        n = max(int(cfg.steps_per_episode), 1)
        per_step = float(cfg.lr_decay) ** (1.0 / n)
    else:
        per_step = float(cfg.lr_decay)

    floor_ratio = min(float(cfg.lr_min) / float(base_lr), 1.0)

    def schedule(step: int) -> float:
        return max(per_step**step, floor_ratio)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule)


class KFPOAgent:
    """Rollout collection + both training stages, sharing one scorer."""

    def __init__(self, state_dim: int, order_dim: int, cfg: KFPOConfig, model: nn.Module):
        self.cfg = cfg
        self.model = model.to(cfg.device)
        self.state_dim = int(state_dim)
        self.order_dim = int(order_dim)
        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=cfg.stage1_lr,
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = make_lr_scheduler(self.optimizer, cfg, cfg.stage1_lr)
        self.stats: Dict[str, float] = {"update": 0}
        self.best_model: Optional[nn.Module] = None
        self.best_score: float = float("-inf")
        self.behaviour_model: Optional[nn.Module] = None

    # ----------------------------------------------------------------- pi+
    def snapshot_behaviour(self) -> nn.Module:
        """Freeze the current weights as the reference for this round's updates."""
        import copy

        self.behaviour_model = copy.deepcopy(self.model).eval()
        for p in self.behaviour_model.parameters():
            p.requires_grad = False
        return self.behaviour_model

    def snapshot_best(self) -> nn.Module:
        """Freeze a copy of the current weights as the reference pi+."""
        import copy

        self.best_model = copy.deepcopy(self.model).eval()
        for p in self.best_model.parameters():
            p.requires_grad = False
        return self.best_model

    def update_best(self, score: float, snapshot: bool = True) -> bool:
        """Adopt the current policy as pi+ if it beats the best seen so far."""

        first = self.best_model is None
        if first or score > self.best_score:
            self.best_score = float(score)
            if snapshot:
                self.snapshot_best()
            return True
        return False

    # ------------------------------------------------------------------ stage 1
    def train_from_buffer(self, buffer: RolloutBuffer) -> Dict[str, float]:
        """Run ``train_iters`` mini-batch updates over a collected rollout."""

        self.model.train()
        n_steps = len(buffer)
        if n_steps == 0:
            return {"n_updates": 0.0, "n_skipped": float(self.cfg.train_iters)}
        agg: Dict[str, List[float]] = {}
        k_used: List[int] = []
        rows_seen: List[int] = []
        last_idx: Optional[List[int]] = None
        k_bounds: List[tuple] = []
        gnorm = 0.0
        n_ok = 0

        kl_base: Optional[float] = None
        n_guard = 0

        k_episode: Optional[int] = None
        if self.cfg.K_sample_unit == "episode":
            k_episode = sample_k(
                self.cfg.k_strategy,
                buffer.max_valid_k(),
                self.rng,
                law=self.cfg.K_random_law,
                endpoint_frac=self.cfg.K_endpoint_frac,
            )

        for _ in range(self.cfg.train_iters):
            idx = draw_batch_indices(
                buffer,
                self.cfg.batch_rows,
                self.rng,
                greedy=False,
                rows_per_epoch=int(getattr(self.cfg, "rows_per_epoch", 0) or 0),
            )
            if not idx:
                continue
            batch = build_minibatch(
                buffer,
                idx,
                self.cfg.k_strategy,
                self.rng,
                norm_mode=self.cfg.norm_mode,
                norm_variant=self.cfg.norm_variant,
                norm_scope=self.cfg.norm_scope,
                reward_shift=self.cfg.reward_shift,
                dispersion_direction=getattr(self.cfg, "dispersion_direction", "reward_to_go"),
                k_override=k_episode,
                k_law=self.cfg.K_random_law,
                k_endpoint_frac=self.cfg.K_endpoint_frac,
                rows_per_epoch=int(getattr(self.cfg, "rows_per_epoch", 0) or 0),
                device=torch.device(self.cfg.device),
            )
            if batch is None:
                continue
            ref = self.behaviour_model
            if self.cfg.kl_reference == "best":
                ref = self.best_model
            elif self.cfg.kl_reference == "none":
                ref = None
            out = kfpo_loss(self.model, batch, self.cfg, best_model=ref)
            guard = float(getattr(self.cfg, "kl_guard", 0.0) or 0.0)
            if guard > 0.0:
                kl_now = float(out.get("kl_raw", out.get("kl", 0.0)))
                if kl_now > guard:
                    self.optimizer.zero_grad(set_to_none=True)
                    boost = float(getattr(self.cfg, "kl_guard_boost", 2.0) or 2.0)
                    if kl_base is None:
                        kl_base = float(self.cfg.kl_coef)
                    self.cfg.kl_coef = float(self.cfg.kl_coef) * boost
                    n_guard += 1
                    continue
            self.optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            gn = nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            if not torch.isfinite(gn):
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.optimizer.step()
            self.scheduler.step()
            gnorm += float(gn)
            n_ok += 1
            for key, val in out.items():
                if key == "loss":
                    continue
                agg.setdefault(key, []).append(float(val))
            k_used.append(batch.k_used)
            rows_seen.append(int(batch.rows_seen))
            last_idx = idx
            k_bounds.extend((int(t), int(batch.k_used)) for t in idx)

        self.stats["update"] += 1
        stats = {k: float(np.mean(v)) for k, v in agg.items()}
        if kl_base is not None:
            self.cfg.kl_coef = kl_base
        stats["n_updates"] = float(n_ok)
        stats["n_skipped"] = float(self.cfg.train_iters - n_ok)
        stats["kl_guard_trips"] = float(n_guard)
        stats["lr"] = float(self.optimizer.param_groups[0]["lr"])
        if n_ok:
            stats["grad_norm"] = gnorm / n_ok
        if k_used:
            stats["k_mean"] = float(np.mean(k_used))
            stats["k_max"] = int(np.max(k_used))
            stats["rows_mean"] = float(np.mean(rows_seen))
            stats["batch_steps"] = len(last_idx) if last_idx else 0
            stats["batch_first_step"] = int(min(last_idx)) if last_idx else -1
            reach = np.array([max(len(buffer) - 1 - t, 0) for t, _ in k_bounds], dtype=np.float64)
            drew = np.array([k for _, k in k_bounds], dtype=np.float64)
            stats["k_endpoint_frac"] = float(np.mean(drew >= reach))
            stats["k_effective_mean"] = float(np.mean(np.minimum(drew, reach)))
        return stats

    # ------------------------------------------------------------------ stage 2
    def build_stage2(self, tuned_model: nn.Module) -> None:
        """Copy the stage-1 scorer into the tuned model and freeze it."""

        tuned_model.load_state_dict(self.model.state_dict(), strict=False)
        for name, param in tuned_model.named_parameters():
            param.requires_grad = name.startswith("controller")
        self.model = tuned_model.to(self.cfg.device)
        self.optimizer = torch.optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.cfg.stage2_lr,
            weight_decay=self.cfg.weight_decay,
        )
        self.scheduler = make_lr_scheduler(self.optimizer, self.cfg, self.cfg.stage2_lr)
        self.best_model = None
