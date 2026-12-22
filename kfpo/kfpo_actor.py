"""KFPO acting path: encode -> pairwise score -> sample or greedy -> central match."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from iddqn.encode import encode_state
from iddqn.matching import match_drivers_to_orders
from kfpo.features import FeatureEncoder

Coord = Tuple[float, float]
Area = Tuple[float, float, float, float]

PAIR_EXTRA_DIM = 2


class KFPOActor:
    """Selects actions for all drivers from a KFPO pairwise scorer."""

    def __init__(
        self,
        net,
        encoder: FeatureEncoder,
        area: Area,
        device: str = "cpu",
        mode: str = "sample",
        epsilon: float = 0.0,
        use_knn: bool = False,
        k_nearest: int = 20,
        pickup_distance_threshold: Optional[float] = None,
        distance_fn: Optional[Callable[[Coord, Coord], float]] = None,
        coord_to_km: Tuple[float, float] = (1.0, 1.0),
        network_distance_is_metres: bool = False,
        allow_idle: bool = True,
        candidates: str = "neighbour",
        network=None,
        pair_extra_dim: int = 0,
        noise_explorer=None,
        dummy_price: str = "prob",
        dummy_price_scale: float = 1.0,
    ):
        self.net = net
        self.encoder = encoder
        self.area = area
        self.device = device
        self.mode = mode
        self.epsilon = float(epsilon)
        self.use_knn = bool(use_knn)
        self.k_nearest = int(k_nearest)
        self.pickup_distance_threshold = pickup_distance_threshold
        self.distance_fn = distance_fn
        self.coord_to_km = coord_to_km
        self.network_distance_is_metres = network_distance_is_metres
        self.allow_idle = bool(allow_idle)
        self.dummy_price = str(dummy_price or "prob")
        # Multiplier for the ``"scale"`` and ``"excess_scale"`` rules (unused by
        # the others).
        self.dummy_price_scale = float(dummy_price_scale)
        # "neighbour" prunes each vehicle's candidate columns to its k nearest
        # orders; "all" scores every capacity-feasible column densely.
        self.candidates = str(candidates)
        self.pair_extra_dim = int(pair_extra_dim)
        self.use_knn = self.use_knn or (self.candidates == "neighbour")
        self._index = None
        if self.use_knn:
            from benchmark.spatial import GridIndex

            self._index = GridIndex(area, 1.0)
        self.network = network
        self.last_assignment_distances: Dict[int, float] = {}

        self.noise_explorer = noise_explorer
        self.last_noise_scale: float = 0.0
        self.last_temperature: float = 1.0
        self.temperature_override: Optional[float] = None

    @property
    def uses_matching(self) -> bool:
        """True when this actor picks actions by solving the assignment problem."""

        return self.mode in ("match", "greedy")

    # ------------------------------------------------------------------ acting
    def _sampling_logits(self, ords, drv, x_order, n_dummy, pair_extra):
        """Logits of the distribution the actor is supposed to sample from."""

        scorer = getattr(self.net, "rescaled_logits", None)
        if callable(scorer):
            return scorer(ords, drv, x_order, n_dummy, pair_extra)
        return self.net.logits(ords, drv, x_order, n_dummy, pair_extra)

    def current_temperature(self, explore_step: Optional[int]) -> float:
        """Softmax temperature for this step; 1.0 when no schedule is attached."""

        if self.temperature_override is not None:
            return float(self.temperature_override)
        exp = self.noise_explorer
        if exp is None or getattr(exp, "schedule", None) is None:
            return 1.0
        return float(exp.schedule.temperature(int(explore_step or 0)))

    def _dummy_price_vec(self, probs_norm, legal, m, n, n_cols):
        """The price vector handed to the matcher for the dummy (decline) column."""

        if n_cols <= m:
            return np.zeros(n)
        p_idle = np.asarray(probs_norm[:, m], dtype=np.float64)
        rule = str(self.dummy_price)
        if rule == "const":
            return np.zeros(n)
        if rule == "scale":
            return p_idle * float(self.dummy_price_scale)
        if rule == "odds":
            return p_idle / np.clip(1.0 - p_idle, 1e-12, None)
        if rule == "logprob":
            return np.log(np.clip(p_idle, 1e-30, None))
        if rule == "maxreal":
            real = np.where(legal[:, :m], probs_norm[:, :m], 0.0)
            return real.max(axis=1) if m > 0 else np.zeros(n)
        if rule == "excess":
            n_real = np.maximum(np.count_nonzero(legal[:, :m], axis=1), 1)
            return p_idle - 1.0 / (n_real + 1.0)
        if rule == "excess_scale":
            n_real = np.maximum(np.count_nonzero(legal[:, :m], axis=1), 1)
            return (p_idle - 1.0 / (n_real + 1.0)) * float(self.dummy_price_scale)
        if rule == "excess_alpha":
            n_real = np.maximum(np.count_nonzero(legal[:, :m], axis=1), 1)
            a = float(self.dummy_price_scale)
            return p_idle - a / (n_real + 1.0)
        # "prob", and anything unrecognised, keeps the default.
        return p_idle

    def act(
        self,
        observations: Dict[int, Dict],
        explore_step: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        record: bool = False,
    ):
        """Choose actions for every driver."""

        if rng is None:
            rng = np.random.default_rng()
        if not observations:
            return {}, {"num_orders": 0, "num_pairs": 0, "cols": None, "probs": None}

        state, driver_ids, order_ids = encode_state(
            observations,
            self.encoder,
            index=self._index,
            k_nearest=self.k_nearest,
            use_knn=self.use_knn,
            pickup_distance_threshold=self.pickup_distance_threshold,
            distance_fn=self.distance_fn,
            coord_to_km=self.coord_to_km,
            network_distance_is_metres=self.network_distance_is_metres,
        )
        n, m = state.n_drivers, state.n_orders

        drv = torch.from_numpy(state.driver_feats).float().to(self.device)
        x_order = torch.zeros((n, 0), device=self.device)
        if m > 0:
            ords = torch.from_numpy(state.order_feats).float().to(self.device)
        else:
            ords = torch.zeros((0, self.encoder.cfg.order_dim), device=self.device)

        n_cols = m + (1 if self.allow_idle else 0)
        pair_extra = None
        if self.pair_extra_dim and m:
            features = self.encoder.encode_pair_extra(
                [observations[d]["self"]["location"] for d in driver_ids],
                [order["origin"] for order in observations[driver_ids[0]]["pending_orders"]],
            )
            pair_extra = torch.from_numpy(features).to(self.device)
        temperature = self.current_temperature(explore_step)
        self.last_temperature = temperature
        with torch.no_grad():
            logits = (
                self._sampling_logits(ords, drv, x_order, n_cols - m, pair_extra)
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            if temperature != 1.0:
                logits = logits / temperature
            if n_cols:
                logits = logits - logits.max(axis=1, keepdims=True)
            np.exp(logits, out=logits)
            denom = logits.sum(axis=1, keepdims=True)
            probs = logits / np.where(denom <= 0, 1.0, denom)
        if probs.shape[1] < n_cols:
            probs = np.concatenate([probs, np.zeros((n, n_cols - probs.shape[1]))], axis=1)

        legal = np.zeros((n, n_cols), dtype=bool)
        if m > 0:
            legal[:, :m] = state.legal_mask
        if self.allow_idle:
            legal[:, m] = True
        # A vehicle with nothing legal may still do nothing; represented as -1.
        has_legal = legal.any(axis=1)

        probs = probs[:, :n_cols] * legal
        row_sum = probs.sum(axis=1, keepdims=True)
        empty = row_sum[:, 0] <= 0
        safe = np.where(row_sum <= 0, 1.0, row_sum)
        probs_norm = probs / safe
        if empty.any():
            probs_norm[empty] = 1.0 / max(n_cols, 1)
        if self.epsilon > 0.0:
            uniform = legal.astype(np.float64)
            cnt = uniform.sum(axis=1, keepdims=True)
            uniform = uniform / np.where(cnt <= 0, 1.0, cnt)
            probs_norm = (1.0 - self.epsilon) * probs_norm + self.epsilon * uniform

        if self.noise_explorer is not None and self.mode != "greedy":
            legal_real = legal.copy()
            legal_real[:, m:] = False
            dummy_mask = None
            if self.allow_idle:
                dummy_mask = np.zeros_like(legal)
                dummy_mask[:, m:] = legal[:, m:]
            probs_norm = self.noise_explorer(
                probs_norm,
                legal_real,
                dummy_mask=dummy_mask,
                step=int(explore_step or 0),
            )
            self.last_noise_scale = float(self.noise_explorer.last_scale)
        else:
            self.last_noise_scale = 0.0

        if self.uses_matching:
            if m > 0:
                q_real = np.where(legal[:, :m], probs_norm[:, :m], -np.inf)
                legal_real = legal[:, :m]
            else:
                q_real = np.zeros((n, 0))
                legal_real = np.zeros((n, 0), dtype=bool)
            if self.allow_idle:
                q_dummy = self._dummy_price_vec(probs_norm, legal, m, n, n_cols)
            else:
                q_dummy = np.full(n, 0.0)
            tried = match_drivers_to_orders(
                q_real,
                q_dummy,
                legal_real,
                allow_idle=self.allow_idle,
            )[0]
            cols = np.where(tried >= 0, tried, m if self.allow_idle else -1)
        else:
            cols = np.array(
                [rng.choice(n_cols, p=probs_norm[i]) if has_legal[i] else -1 for i in range(n)],
                dtype=np.int64,
            )
        cols = np.where(has_legal, cols, -1)

        attempted = cols.copy()
        old_probs = np.array([probs_norm[i, cols[i]] if cols[i] >= 0 else 0.0 for i in range(n)])

        if self.uses_matching:
            resolved = cols
        else:
            resolved = resolve_conflicts(cols, legal, n_real=m, rng=rng)

        actions: Dict[int, Dict] = {}
        for i, did in enumerate(driver_ids):
            c = int(resolved[i])
            if 0 <= c < m:
                actions[did] = {"orders": [order_ids[c]]}
            else:
                actions[did] = {"orders": []}

        debug = {
            "num_orders": m,
            "num_pairs": int(legal[:, :m].sum()) if m else 0,
            "driver_ids": driver_ids,
            "order_ids": order_ids,
            "cols": attempted if record else None,
            "resolved": resolved,
            "probs": old_probs if record else None,
            # The mask and epsilon are only useful to the loss when it has the
            # matched columns too, so they are reported under the same flag.
            "legal": legal if record else None,
            "probs_matrix": probs_norm if record else None,
            "epsilon": self.epsilon,
            "temperature": self.last_temperature,
            "noise_scale": self.last_noise_scale,
            "acted": (attempted >= 0) if record else None,
            "n_cols": n_cols,
            "n_dummy": 1 if self.allow_idle else 0,
            "pair_feats": pair_extra if record else None,
        }
        self.last_assignment_distances = self._matched_pickup_distances(
            observations, driver_ids, order_ids, resolved, m
        )
        return actions, debug

    # -------------------------------------------------------- pickup-distance log
    def _matched_pickup_distances(
        self,
        observations: Dict[int, Dict],
        driver_ids: List[int],
        order_ids: List[int],
        resolved: np.ndarray,
        m: int,
    ) -> Dict[int, float]:
        """Price the pairs that were actually matched, for the recorder."""

        out: Dict[int, float] = {}
        if m <= 0 or not order_ids:
            return out
        pending = observations[driver_ids[0]]["pending_orders"]
        origins = {o["order_id"]: o["origin"] for o in pending}
        locs = {did: observations[did]["self"]["location"] for did in driver_ids}
        for i, c in enumerate(resolved):
            c = int(c)
            if not (0 <= c < m):
                continue  # idled, or nothing legal
            oid = order_ids[c]
            if oid not in origins:
                continue
            origin = origins[oid]
            loc = locs.get(driver_ids[i])
            if loc is None:
                continue
            if self.network is not None:
                out[oid] = float(self.network.distance(origin, loc))
            else:
                kx, ky = self.coord_to_km
                dx = (loc[0] - origin[0]) * kx
                dy = (loc[1] - origin[1]) * ky
                out[oid] = float(np.hypot(dx, dy)) * 1000.0
        return out


def resolve_conflicts(
    cols: np.ndarray,
    legal: np.ndarray,
    n_real: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Turn per-vehicle preferred columns into a conflict-free assignment."""

    n = cols.shape[0]
    if n == 0:
        return cols
    if rng is None:
        rng = np.random.default_rng()
    contested_upto = legal.shape[1] if n_real is None else int(n_real)
    out = np.full(n, -1, dtype=np.int64)
    claimed: set = set()
    for i in rng.permutation(n):
        c = int(cols[i])
        if c < 0:
            continue
        if not legal[i, c]:
            continue
        if c < contested_upto:
            if c in claimed:
                continue
            claimed.add(c)
        out[i] = c
    return out


class _GreedyActorDispatch:
    """Evaluation-mode wrapper, named to match ``benchmark.evaluate.load_rl_dispatch``."""

    def __init__(self, actor: KFPOActor, network=None):
        self._actor = actor
        self._network = network
        self.last_assignment_distances = None

    def act(self, observations):
        missing = object()
        previous = {
            name: getattr(self._actor, name, missing)
            for name in ("mode", "epsilon", "temperature_override")
        }
        try:
            self._actor.mode = "greedy"
            self._actor.epsilon = 0.0
            self._actor.temperature_override = 1.0
            actions, _debug = self._actor.act(observations, explore_step=None)
            self.last_assignment_distances = getattr(self._actor, "last_assignment_distances", None)
            return actions
        finally:
            for name, value in previous.items():
                if value is missing:
                    if hasattr(self._actor, name):
                        delattr(self._actor, name)
                else:
                    setattr(self._actor, name, value)

    def reset_episode(self):
        if hasattr(self._actor, "reset_episode"):
            self._actor.reset_episode()
