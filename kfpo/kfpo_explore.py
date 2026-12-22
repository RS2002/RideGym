"""Exploration noise for the KFPO actor, in the same three flavours as IDDQN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

SPIKE = 1e8


@dataclass
class TemperatureSchedule:
    """Softmax temperature annealed toward 1.0 over the run."""

    t0: float = 2.0
    mode: str = "exponential"
    decay: float = 0.99
    decay_steps: int = 10_000
    total_episodes: int = 0
    anneal_frac: float = 0.0

    def effective_decay(self) -> float:
        """Per-episode decay implied by ``anneal_frac`` and ``total_episodes``."""

        n = int(self.anneal_frac * int(self.total_episodes))
        if n <= 0 or self.t0 == 1.0:
            return self.decay
        tol = 0.05  # 95% of the way from t0 back to 1.0
        return float(tol ** (1.0 / n))

    def temperature(self, step: int) -> float:
        if self.t0 == 1.0:
            return 1.0
        if self.mode == "exponential":
            t = 1.0 + (self.t0 - 1.0) * (self.effective_decay() ** max(step, 0))
        elif self.mode == "linear":
            n = int(self.anneal_frac * int(self.total_episodes)) or self.decay_steps
            frac = max(0.0, 1.0 - step / max(n, 1))
            t = 1.0 + (self.t0 - 1.0) * frac
        else:
            t = 1.0
        return float(max(t, 1e-6))


class ProbNoiseExplorer:
    """Perturbs a KFPO probability matrix the way IDDQN perturbs a Q-matrix."""

    def __init__(
        self,
        noise_kind: str = "none",
        noise_coef: float = 1.0,
        scale_floor: float = 0.001,
        normalize_pool: bool = True,
        include_dummy: bool = True,
        schedule: Optional[TemperatureSchedule] = None,
        seed: int = 0,
        noise_decay_mode: str = "none",
        noise_anneal_frac: float = 0.5,
        noise_final_ratio: float = 0.0,
        noise_total_episodes: int = 0,
    ):
        if noise_kind not in ("none", "std", "bsc"):
            raise ValueError("noise_kind must be one of 'none'/'std'/'bsc', got %r" % (noise_kind,))
        self.noise_kind = str(noise_kind)
        self.noise_coef = float(noise_coef)
        self.scale_floor = float(scale_floor)
        self.normalize_pool = bool(normalize_pool)
        self.include_dummy = bool(include_dummy)
        self.schedule = schedule
        self.rng = np.random.default_rng(seed)
        if noise_decay_mode not in ("none", "linear"):
            raise ValueError("noise_decay_mode must be 'none' or 'linear'")
        if not 0.0 < float(noise_anneal_frac) <= 1.0:
            raise ValueError("noise_anneal_frac must be in (0, 1]")
        if not 0.0 <= float(noise_final_ratio) <= 1.0:
            raise ValueError("noise_final_ratio must be in [0, 1]")
        self.noise_decay_mode = str(noise_decay_mode)
        self.noise_anneal_frac = float(noise_anneal_frac)
        self.noise_final_ratio = float(noise_final_ratio)
        self.set_episode_budget(noise_total_episodes)
        # The actor passes environment steps.  The trainer sets this once per
        # collected episode so noise uses the same episode clock as epsilon.
        self.episode_override: Optional[int] = None
        self.last_scale: float = 0.0

    @classmethod
    def from_config(cls, cfg, seed: int = 0) -> "ProbNoiseExplorer":
        """Build from a :class:`kfpo.kfpo_agent.KFPOConfig`."""

        sched = None
        if float(getattr(cfg, "temp_start", 1.0)) != 1.0:
            sched = TemperatureSchedule(
                t0=float(cfg.temp_start),
                mode=str(getattr(cfg, "temp_mode", "exponential")),
                decay=float(getattr(cfg, "temp_decay", 0.99)),
                decay_steps=int(getattr(cfg, "temp_decay_steps", 10_000)),
                total_episodes=int(getattr(cfg, "temp_total_episodes", 0) or 0),
                anneal_frac=float(getattr(cfg, "temp_anneal_frac", 0.0) or 0.0),
            )
        return cls(
            noise_kind=str(getattr(cfg, "noise_kind", "none")),
            noise_coef=float(getattr(cfg, "noise_coef", 1.0)),
            scale_floor=float(getattr(cfg, "scale_floor", 0.001)),
            normalize_pool=bool(getattr(cfg, "noise_normalize_pool", True)),
            include_dummy=bool(getattr(cfg, "noise_include_dummy", True)),
            schedule=sched,
            seed=seed,
            noise_decay_mode=str(getattr(cfg, "noise_decay_mode", "none")),
            noise_anneal_frac=float(getattr(cfg, "noise_anneal_frac", 0.5)),
            noise_final_ratio=float(getattr(cfg, "noise_final_ratio", 0.0)),
            noise_total_episodes=int(getattr(cfg, "noise_total_episodes", 0) or 0),
        )

    def set_episode_budget(self, total_episodes: int) -> None:
        """Set the planned episode budget before using budget-based noise."""
        if int(total_episodes) != total_episodes or int(total_episodes) < 0:
            raise ValueError("noise_total_episodes must be a non-negative integer")
        self.noise_total_episodes = int(total_episodes)

    def noise_multiplier(self, step: int = 0) -> float:
        """Independent noise amplitude; linear reaches its endpoint exactly."""

        if self.noise_decay_mode == "none":
            return 1.0
        if self.noise_total_episodes <= 0:
            raise ValueError("linear noise decay requires a positive episode budget")
        episode = self.episode_override if self.episode_override is not None else step
        end = self.noise_anneal_frac * self.noise_total_episodes
        progress = min(max(float(episode), 0.0) / end, 1.0)
        if progress == 1.0:
            return self.noise_final_ratio
        return 1.0 - (1.0 - self.noise_final_ratio) * progress

    @property
    def active(self) -> bool:
        """True when this explorer can change the sampled action at all."""

        return self.noise_kind != "none"

    # ------------------------------------------------------------------ scale
    def _pool(
        self, probs: np.ndarray, legal: np.ndarray, dummy_mask: Optional[np.ndarray]
    ) -> np.ndarray:
        """Legal entries of ``probs`` pooled across rows (IDDQN's ``pool``)."""

        parts = []
        if legal.any():
            parts.append(probs[legal].ravel())
        if self.include_dummy and dummy_mask is not None and dummy_mask.any():
            parts.append(probs[dummy_mask].ravel())
        if not parts:
            return np.array([])
        return np.concatenate(parts)

    def _stat(self, pool: np.ndarray) -> float:
        if pool.size == 0:
            return 0.0
        if self.normalize_pool:
            sd = float(pool.std())
            if sd > 0.0:
                pool = (pool - float(pool.mean())) / sd
        return max(float(pool.std()), self.scale_floor)

    def scale(
        self, probs: np.ndarray, legal: np.ndarray, dummy_mask: Optional[np.ndarray], step: int
    ) -> float:
        """Noise scale ``noise_coef * stat * t * noise_multiplier``."""

        if self.noise_kind == "none":
            self.last_scale = 0.0
            return 0.0
        t = self.schedule.temperature(step) if self.schedule is not None else 1.0
        if t <= 0.0:
            self.last_scale = 0.0
            return 0.0
        s = self.noise_coef * self._stat(self._pool(probs, legal, dummy_mask)) * t
        if self.noise_decay_mode != "none":
            s *= self.noise_multiplier(step)
        self.last_scale = float(s)
        return float(s)

    # ------------------------------------------------------------------ apply
    def __call__(
        self,
        probs: np.ndarray,
        legal: np.ndarray,
        dummy_mask: Optional[np.ndarray] = None,
        step: int = 0,
    ) -> np.ndarray:
        """Noised copy of ``probs`` as a SAMPLING distribution; illegal stay 0."""

        out = probs.copy()
        if self.noise_kind == "none" or probs.size == 0:
            return out
        s = self.scale(probs, legal, dummy_mask, step)
        if s <= 0.0:
            return out

        if self.noise_kind == "bsc":
            p = float(min(max(s, 0.0), 1.0))
            hit = self.rng.random(size=probs.shape) < p
            out = np.where(legal & hit, SPIKE, out)
            if dummy_mask is not None:
                out = np.where(dummy_mask & hit, SPIKE, out)
        else:
            noise = self.rng.standard_normal(size=probs.shape) * s
            out = np.where(legal, out + noise, out)
            if dummy_mask is not None:
                out = np.where(dummy_mask, out + noise, out)
        return self._to_distribution(out, legal, dummy_mask)

    @staticmethod
    def _to_distribution(
        noisy: np.ndarray,
        legal: np.ndarray,
        dummy_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Clip to the legal set, floor at 0, renormalise each row to sum 1."""
        allowed = legal.copy()
        if dummy_mask is not None:
            allowed |= dummy_mask
        out = np.where(allowed, np.clip(noisy, 0.0, None), 0.0)
        rs = out.sum(axis=1, keepdims=True)
        degenerate = rs <= 0.0
        out = out / np.where(degenerate, 1.0, rs)
        if degenerate.any():
            u = allowed.astype(np.float64)
            cnt = u.sum(axis=1, keepdims=True)
            u = u / np.where(cnt <= 0, 1.0, cnt)
            out = np.where(degenerate, u, out)
        return out
