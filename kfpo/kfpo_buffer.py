"""KFPO rollout storage and the K-forward advantage estimator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Sentinel used wherever a vehicle took no bid this step (a dummy action).
DUMMY_ACTION = -1


@dataclass
class StepRecord:
    """One decision epoch of the whole fleet."""

    time: float
    driver_ids: List[int] = field(default_factory=list)
    driver_feats: torch.Tensor = None  # (n_vehicles, state_dim)
    commit_feats: torch.Tensor = None  # (n_vehicles, x_order_dim)
    order_feats: torch.Tensor = None  # (n_orders, order_dim)
    order_ids: List[int] = field(default_factory=list)
    n_dummy: int = 0
    actions: List[int] = field(default_factory=list)  # chosen column index
    probs: List[float] = field(default_factory=list)  # behaviour prob of it
    rewards: torch.Tensor = None  # (n_vehicles,)
    acted: List[bool] = field(default_factory=list)  # bidder this step?
    resolved: List[int] = field(default_factory=list)
    legal: Optional[np.ndarray] = None  # (n_vehicles, n_cols)
    epsilon: float = 0.0
    temperature: float = 1.0
    pair_feats: Optional[torch.Tensor] = None

    def __len__(self) -> int:
        return len(self.driver_ids)

    @property
    def n_cols(self) -> int:
        return len(self.order_ids) + self.n_dummy

    @property
    def n_acted(self) -> int:
        """Vehicles in this epoch whose bid was actually executed."""

        n_cols = self.n_cols
        return sum(1 for i in self._scored_rows(n_cols))

    def _scored_rows(self, n_cols: int) -> List[int]:
        """Row indices that enter the gradient: executed decisions only."""

        if not self.acted:
            return []
        has_res = len(self.resolved) == len(self.acted)
        out: List[int] = []
        for i, a in enumerate(self.acted):
            if not a:
                continue
            col = int(self.actions[i])
            if not (0 <= col < n_cols):
                continue
            if has_res and int(self.resolved[i]) != col:
                continue
            out.append(i)
        return out


class RolloutBuffer:
    """Fleet rollout: a list of :class:`StepRecord`, one per decision epoch."""

    def __init__(self, gamma: float = 0.99):
        self.gamma = float(gamma)
        self.steps: List[StepRecord] = []

    # ------------------------------------------------------------------ build
    def add(self, record: StepRecord) -> None:
        self.steps.append(record)

    def __len__(self) -> int:
        return len(self.steps)

    # ------------------------------------------------------- K-forward returns
    def k_forward_returns(self, k: int) -> List[np.ndarray]:
        """Return the K-forward return of every vehicle at every logged step."""

        if k < 0:
            raise ValueError("K-forward horizon must be non-negative")
        T = len(self.steps)
        out: List[np.ndarray] = []
        for t in range(T):
            last = min(t + k, T - 1)
            acc = np.zeros(len(self.steps[t]), dtype=np.float64)
            for tau, s in enumerate(self.steps[t : last + 1]):
                r = s.rewards.detach().cpu().numpy().astype(np.float64)
                if r.shape[0] == acc.shape[0]:
                    acc += (self.gamma**tau) * r
                else:
                    # Vehicle set changed inside the window (should not happen
                    # within an episode, but guard rather than broadcast-crash).
                    raise ValueError("vehicle count changed inside a K-forward window at t=%d" % t)
            out.append(acc)
        return out

    def max_valid_k(self) -> int:
        """Largest K that still stays inside the collected rollout."""
        return max(len(self.steps) - 1, 0)

    def matched_masks(self) -> List[np.ndarray]:
        """Per step, a boolean mask of the vehicles that executed a real order."""

        out: List[np.ndarray] = []
        for s in self.steps:
            n = len(s)
            mask = np.zeros(n, dtype=bool)
            n_real = len(s.order_ids)
            if len(s.resolved) == n:
                for i, c in enumerate(s.resolved):
                    if 0 <= int(c) < n_real:
                        mask[i] = True
            out.append(mask)
        return out

    # ------------------------------------------------------------ normalisation
    @staticmethod
    def normalize_step(returns: np.ndarray, mode: str = "fleet") -> np.ndarray:
        """Normalise one step's returns into z-scores."""

        if returns.size == 0:
            return returns
        if mode == "none":
            return returns
        mu = float(np.mean(returns))
        sd = float(np.std(returns))
        return (returns - mu) / (sd + 1e-8)


NORM_VARIANTS = ("all_vehicles", "served_only", "pooled")

#: Old spelling -> current spelling.  Read-only compatibility; do not extend.
NORM_ALIASES = {
    "fleet": "all_vehicles",
    "matched": "served_only",
    "buffer": "pooled",
}


def resolve_norm_variant(variant: str) -> str:
    """Map a (possibly historical) ``norm_variant`` onto its current name."""

    v = str(variant)
    v = NORM_ALIASES.get(v, v)
    if v not in NORM_VARIANTS:
        raise ValueError(
            "norm_variant must be one of %s (or a historical alias %s); got %r"
            % (list(NORM_VARIANTS), sorted(NORM_ALIASES), variant)
        )
    return v


NORM_SCOPES = ("per_step", "whole")


def compute_advantages(
    buffer: "RolloutBuffer",
    returns_per_step: Sequence[np.ndarray],
    variant: str = "all_vehicles",
    scope: str = "per_step",
    shift: float = 0.0,
) -> List[np.ndarray]:
    """Turn K-forward returns into advantages under a named convention."""

    variant = resolve_norm_variant(variant)
    if variant == "pooled":
        scope = "whole"
    if scope not in NORM_SCOPES:
        raise ValueError("norm_scope must be one of %s; got %r" % (list(NORM_SCOPES), scope))
    if shift:
        returns_per_step = [r + shift for r in returns_per_step]

    if variant == "served_only":
        masks = buffer.matched_masks()
        if scope == "whole":
            pool = [r[m] for r, m in zip(returns_per_step, masks) if m.any()]
            if not pool:
                return [np.zeros_like(r) for r in returns_per_step]
            all_vals = np.concatenate(pool)
            mu = float(np.mean(all_vals))
            sd = float(np.std(all_vals)) + 1e-8
            return [np.where(m, (r - mu) / sd, 0.0) for r, m in zip(returns_per_step, masks)]
        out: List[np.ndarray] = []
        for r, m in zip(returns_per_step, masks):
            if not m.any():
                out.append(np.zeros_like(r))
                continue
            sub = r[m]
            mu = float(np.mean(sub))
            sd = float(np.std(sub)) + 1e-8
            out.append(np.where(m, (r - mu) / sd, 0.0))
        return out

    # all_vehicles / pooled
    if scope == "whole":
        pool = [r for r in returns_per_step if r.size]
        if not pool:
            return [np.zeros_like(r) for r in returns_per_step]
        all_vals = np.concatenate(pool)
        mu = float(np.mean(all_vals))
        sd = float(np.std(all_vals)) + 1e-8
        return [(r - mu) / sd for r in returns_per_step]
    return [RolloutBuffer.normalize_step(r, mode="fleet") for r in returns_per_step]


def record_from_debug(
    debug: Dict,
    observations: Dict[int, Dict],
    rewards: Dict[int, float],
    encoder,
    time: Optional[float] = None,
    device: torch.device = torch.device("cpu"),
) -> StepRecord:
    """Turn one epoch's actor debug block into a :class:`StepRecord`."""

    driver_ids = list(debug["driver_ids"])
    order_ids = list(debug["order_ids"])
    acted = debug.get("acted")
    cols = debug.get("cols")
    probs = debug.get("probs")
    resolved = debug.get("resolved")

    if time is None:
        if not observations:
            raise ValueError(
                "record_from_debug needs either a `time` or a non-empty "
                "`observations` to read it from"
            )
        time = float(next(iter(observations.values()))["time"])

    drv_np = (
        np.stack([encoder.encode_driver(observations[d]["self"], time) for d in driver_ids]).astype(
            np.float32
        )
        if driver_ids
        else np.zeros((0, encoder.cfg.driver_dim), np.float32)
    )

    n_orders = len(order_ids)
    if n_orders > 0:
        ord_np = np.stack(
            [
                encoder.encode_order(observations[driver_ids[0]]["pending_orders"][j])
                for j in range(n_orders)
            ]
        ).astype(np.float32)
    else:
        ord_np = np.zeros((0, encoder.cfg.order_dim), dtype=np.float32)

    r_np = (
        np.array([float(rewards[d]) for d in driver_ids], dtype=np.float32)
        if driver_ids
        else np.zeros(0, dtype=np.float32)
    )

    return StepRecord(
        time=float(time),
        driver_ids=driver_ids,
        driver_feats=torch.from_numpy(drv_np).to(device),
        commit_feats=torch.zeros((len(driver_ids), 0), device=device),
        order_feats=torch.from_numpy(ord_np).to(device),
        order_ids=order_ids,
        n_dummy=int(debug.get("n_dummy", 0)),
        actions=[
            int(c) if c is not None else DUMMY_ACTION
            for c in (cols if cols is not None else [-1] * len(driver_ids))
        ],
        probs=[float(p) for p in (probs if probs is not None else [0.0] * len(driver_ids))],
        rewards=torch.from_numpy(r_np).to(device),
        acted=[bool(a) for a in (acted if acted is not None else [False] * len(driver_ids))],
        resolved=[
            int(c) if c is not None else -1
            for c in (resolved if resolved is not None else [-1] * len(driver_ids))
        ],
        legal=debug.get("legal"),
        epsilon=float(debug.get("epsilon", 0.0)),
        temperature=float(debug.get("temperature", 1.0)),
        pair_feats=debug.get("pair_feats"),
    )


def dispersion_delta(
    buffer: RolloutBuffer,
    step_indices: Sequence[int],
    direction: str = "reward_to_go",
) -> List[float]:
    """Per-step cross-agent dispersion change, one value per batched epoch."""

    T = len(buffer.steps)
    if T == 0:
        return []
    cum = [0.0] * T
    if direction == "forward":
        # Running total per vehicle from step 0, undiscounted -- the reference's
        # ``total_reward_list[i] += ...`` with no gamma.
        acc: Optional[np.ndarray] = None
        for t in range(T):
            r = buffer.steps[t].rewards.detach().cpu().numpy().astype(np.float64)
            if acc is None or acc.shape[0] != r.shape[0]:
                acc = r.copy()
            else:
                acc = r + acc
            cum[t] = float(np.std(acc))
    else:
        # Cumulative discounted reward from each step to the rollout end.
        acc = None
        for t in range(T - 1, -1, -1):
            r = buffer.steps[t].rewards.detach().cpu().numpy().astype(np.float64)
            if acc is None or acc.shape[0] != r.shape[0]:
                acc = r.copy()
            else:
                acc = r + buffer.gamma * acc
            cum[t] = float(np.std(acc))

    out: List[float] = []
    for t in step_indices:
        t_next = min(t + 1, T - 1)
        out.append(cum[t_next] - cum[t])
    return out


def sample_k(
    strategy: str,
    max_k: int,
    rng: np.random.Generator,
    law: str = "mixed",
    endpoint_frac: float = 0.10,
) -> int:
    """Draw one K for a whole rollout, for ``K_sample_unit="episode"``."""

    if strategy != "random":
        return _draw_k(strategy, 0, max_k, rng)
    if max_k <= 0:
        return 0
    if law not in ("mixed", "log_uniform", "uniform"):
        raise ValueError("unknown K sampling law: %r" % (law,))
    if rng.random() < endpoint_frac:
        return 0
    if law == "uniform":
        return int(rng.integers(0, max_k + 1))
    return draw_k_random_law(max_k, rng, law)


def draw_k_random_law(max_k: int, rng: np.random.Generator, law: str = "mixed") -> int:
    """The non-endpoint half of ``sample_k``, on ``[1, max_k]`` and clamped."""

    if max_k <= 0:
        return 0
    if law == "uniform":
        return int(rng.integers(1, max_k + 1))
    if law == "mixed" and rng.random() >= 0.5:
        return int(rng.integers(1, max_k + 1))
    lo = np.log(0.5)
    hi = np.log(float(max_k) + 0.5)
    k = int(np.floor(float(np.exp(rng.uniform(lo, hi))) + 0.5))
    return int(min(max(k, 1), max_k))


def _draw_k(
    strategy: str,
    t: int,
    max_k: int,
    rng: np.random.Generator,
    law: str = "mixed",
    endpoint_frac: float = 0.10,
) -> int:
    """Pick the truncation horizon for one mini-batch."""

    if strategy == "ospo":
        return 0
    if strategy == "grpo":
        return max_k
    if strategy == "random":
        # Same law as the episode-unit draw, so the two units differ only in how
        # often K changes and not in what they sample
        if rng.random() < endpoint_frac:
            return 0
        return draw_k_random_law(max_k, rng, law)
    if strategy.startswith("fixed:"):
        return min(int(strategy.split(":", 1)[1]), max_k)
    raise ValueError("unknown K strategy: %r" % strategy)


def draw_batch_indices(
    buffer: RolloutBuffer,
    max_rows: int,
    rng: np.random.Generator,
    greedy: bool = False,
    rows_per_epoch: int = 0,
) -> List[int]:
    """Pick decision epochs whose total bidder count is near ``max_rows``."""

    n_steps = len(buffer)
    if n_steps == 0:
        return []
    order = np.arange(n_steps) if greedy else rng.permutation(n_steps)
    picked: List[int] = []
    rows = 0
    for t in order:
        cost = int(buffer.steps[int(t)].n_acted)
        if rows_per_epoch:
            cost = min(cost, int(rows_per_epoch))
        if picked and rows + cost > max_rows:
            continue
        picked.append(int(t))
        rows += cost
        if rows >= max_rows:
            break
    return sorted(picked)


@dataclass
class KFPOMinibatch:
    """Keep fleet context, including vehicles outside the sampled loss rows."""

    groups: List[Tuple[StepRecord, List[int]]]
    old_probs: torch.Tensor
    advantages: torch.Tensor
    weights: torch.Tensor
    dispersion_delta: torch.Tensor
    k_used: int

    @property
    def rows_seen(self):
        return self.old_probs.numel()


def build_minibatch(
    buffer: RolloutBuffer,
    step_indices: Sequence[int],
    k_strategy: str,
    rng: np.random.Generator,
    norm_mode: str = "fleet",
    norm_variant: str = "all_vehicles",
    rows_per_epoch: int = 0,
    norm_scope: str = "per_step",
    reward_shift: float = 0.0,
    dispersion_direction: str = "reward_to_go",
    k_override: Optional[int] = None,
    k_law: str = "mixed",
    k_endpoint_frac: float = 0.10,
    device: torch.device = torch.device("cpu"),
) -> Optional[KFPOMinibatch]:
    """Sample complete decisions and align their selected vehicle rows."""

    if not step_indices:
        return None
    max_k = buffer.max_valid_k()
    if k_override is None:
        # Per-batch arm: a fresh K every gradient step, from the same law the
        # episode-unit arm uses (see ``_draw_k``).
        k = _draw_k(k_strategy, 0, max_k, rng, law=k_law, endpoint_frac=k_endpoint_frac)
    else:
        k = int(min(max(int(k_override), 0), max_k))

    returns = buffer.k_forward_returns(k)
    if norm_mode == "none":
        advs = [r + reward_shift for r in returns] if reward_shift else returns
    else:
        advs = compute_advantages(
            buffer,
            returns,
            variant=norm_variant,
            scope="whole" if norm_mode == "batch" else norm_scope,
            shift=reward_shift,
        )
    d_deltas = dispersion_delta(buffer, step_indices, direction=dispersion_direction)

    groups = []
    old_probs, advantages, weights, dispersion = [], [], [], []
    for t, delta in zip(step_indices, d_deltas):
        record = buffer.steps[t]
        indices = record._scored_rows(record.n_cols)
        if not indices or not record.order_ids:
            continue
        if rows_per_epoch and len(indices) > rows_per_epoch:
            indices = sorted(rng.choice(indices, size=rows_per_epoch, replace=False).tolist())
        groups.append((record, indices))
        old_probs.extend(record.probs[i] for i in indices)
        advantages.extend(advs[t][indices])
        weights.extend([len(record) / len(indices)] * len(indices))
        dispersion.extend([delta] * len(indices))

    if not groups:
        return None

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32, device=device)

    return KFPOMinibatch(
        groups, tensor(old_probs), tensor(advantages), tensor(weights), tensor(dispersion), k
    )


def score_minibatch(model, batch: KFPOMinibatch, *, compute_entropy=False):
    """Re-score each step in its original row order and candidate set.

    A scale-controller update must see the same fleet as collection. Two
    steps can have identical order IDs but different waiting times.
    """
    logps, entropies = [], []
    for record, rows in batch.groups:
        distribution = model(
            record.order_feats,
            record.driver_feats,
            record.commit_feats,
            record.n_dummy,
            record.pair_feats,
        )[rows]
        if record.temperature != 1.0:
            distribution = (distribution.clamp_min(1e-30).log() / record.temperature).softmax(-1)
        if record.legal is not None:
            legal = torch.as_tensor(record.legal[rows], device=distribution.device)
            distribution = distribution * legal
            distribution = distribution / distribution.sum(-1, keepdim=True).clamp_min(1e-12)
            if record.epsilon:
                uniform = legal / legal.sum(-1, keepdim=True).clamp_min(1)
                distribution = (1 - record.epsilon) * distribution + record.epsilon * uniform
        actions = torch.tensor([record.actions[i] for i in rows], device=distribution.device)
        logp = distribution.clamp_min(1e-12).log()
        logps.append(logp.gather(1, actions[:, None]).squeeze(1))
        if compute_entropy:
            entropies.append(-(distribution * logp).sum(-1))
    entropy = torch.cat(entropies).mean() if entropies else batch.advantages.new_zeros(())
    return torch.cat(logps), entropy
