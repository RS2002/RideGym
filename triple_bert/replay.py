"""Whole-state replay and complete, driver-aligned Monte Carlo labels."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from .features import State


@dataclass(frozen=True)
class Transition:
    state: State
    action: np.ndarray
    rewards: np.ndarray
    next_state: State
    done: bool
    discounted_return: float | None = None
    discounted_driver_returns: np.ndarray | None = None


def label_episode(trajectory, gamma, reward_scale):
    """The fleet target is scaled, the per-driver regression uses raw returns."""
    if not trajectory or not trajectory[-1].done or any(t.done for t in trajectory[:-1]):
        raise ValueError("Return labels require a complete episode")
    future = {}
    total = 0.0
    labelled = []
    for row in reversed(trajectory):
        values = row.rewards.copy()
        total = float(values.sum()) * reward_scale + gamma * total
        for i, driver in enumerate(row.state.driver_ids):
            values[i] += gamma * future.get(driver, 0.0)
        future = dict(zip(row.state.driver_ids, values.tolist()))
        labelled.append(replace(row, discounted_return=total, discounted_driver_returns=values))
    return labelled[::-1]


class Replay:
    """Snapshots own their arrays, adjacent transitions share the boundary state."""

    def __init__(self, capacity, seed):
        self.items = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def sample(self, size):
        return self.rng.sample(list(self.items), min(size, len(self.items)))
