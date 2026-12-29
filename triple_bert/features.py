"""RideGym observation adapter with fixed, checkpointed normalization.

Route task tokens use the current stops in true planner order.
Every currently committed stop is retained; no route is truncated.
Pending orders remain feature tokens, but only orders that survive the next
step's timeout cancellation may be selected through ``State.legal``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class State:
    drivers: np.ndarray
    driver_seq: np.ndarray
    driver_mask: np.ndarray
    orders: np.ndarray
    legal: np.ndarray
    global_map: np.ndarray
    driver_ids: list
    order_ids: list
    remaining: int
    routes: np.ndarray | None = None

    def tensors(self, device="cpu"):
        import torch

        keys = ("drivers", "driver_seq", "driver_mask", "orders", "legal", "global_map")
        values = {key: torch.as_tensor(getattr(self, key), device=device) for key in keys}
        if self.routes is not None:
            values["routes"] = torch.as_tensor(self.routes, device=device)
        values["remaining"] = self.remaining
        return values


class Encoder:
    """Encode one decision, preserving IDs, real capacities, and map history.

    The two static map channels are normalized cell-center x/y. Each dynamic
    frame holds pending pickup counts, available vehicle counts, and their true
    remaining capacity, in that order. All count scales are fixed at creation.
    ``feature_config`` restores those scales rather than inferring test scales.
    """

    sequence_schema = "planned_stops_untruncated"

    def __init__(self, bm, model_cfg, area, network=None, feature_config=None):
        self.bm = bm
        self.model_cfg = model_cfg
        self.network = network
        cap = np.asarray(bm.driver_capacity, dtype=float)
        cap_norm = float(np.max(cap)) if cap.size else 1.0
        self._cfg = {
            "schema_version": 1,
            "area": list(area),
            "max_capacity": max(cap_norm, 1.0),
            "max_wait": float(bm.order_timeout or bm.horizon),
            "horizon": float(bm.horizon),
            "num_drivers": int(bm.num_drivers),
            "trip_count_scale": max(float(bm.num_orders), 1.0),
            "vehicle_count_scale": max(float(bm.num_drivers), 1.0),
            "capacity_scale": max(float(bm.num_drivers) * cap_norm, 1.0),
            "grid_h": int(model_cfg.grid_h),
            "grid_w": int(model_cfg.grid_w),
            "map_history": int(model_cfg.map_history),
            "map_vehicles_available_only": True,
            "driver_sequence": self.sequence_schema,
        }
        if feature_config is not None:
            supplied = dict(feature_config)
            if supplied.get("schema_version") != 1:
                raise ValueError("unsupported Triple-BERT feature schema")
            missing = set(self._cfg) - set(supplied)
            if missing:
                raise ValueError(f"incomplete checkpoint feature configuration: {sorted(missing)}")
            for key in ("grid_h", "grid_w", "map_history"):
                if int(supplied[key]) != self._cfg[key]:
                    raise ValueError(f"checkpoint/model mismatch for {key}")
            self._cfg.update(supplied)
        if self._cfg["driver_sequence"] != self.sequence_schema:
            raise ValueError(f"Expected driver sequence schema {self.sequence_schema}")
        if self._cfg["map_vehicles_available_only"] is not True:
            raise ValueError("unsupported Triple-BERT map availability convention")
        self.area = tuple(float(x) for x in self._cfg["area"])
        if len(self.area) != 4 or not np.isfinite(self.area).all():
            raise ValueError("area must contain four finite bounds")
        self.x0, self.y0, x1, y1 = self.area
        if x1 <= self.x0 or y1 <= self.y0:
            raise ValueError("area must have positive width and height")
        self.xspan, self.yspan = x1 - self.x0, y1 - self.y0
        for key in (
            "max_capacity",
            "max_wait",
            "horizon",
            "trip_count_scale",
            "vehicle_count_scale",
            "capacity_scale",
        ):
            if not np.isfinite(self._cfg[key]) or self._cfg[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        self.h, self.w = int(self._cfg["grid_h"]), int(self._cfg["grid_w"])
        self.history_len = int(self._cfg["map_history"]) + 1
        if self.h < 1 or self.w < 1 or self.history_len < 1:
            raise ValueError("invalid map dimensions/history")
        yy, xx = np.meshgrid(
            (np.arange(self.h) + 0.5) / self.h, (np.arange(self.w) + 0.5) / self.w, indexing="ij"
        )
        self._static = np.stack([xx, yy]).astype(np.float32)
        self.reset()

    def to_dict(self):
        result = dict(self._cfg)
        result["area"] = list(self.area)
        return result

    feature_config = to_dict

    def reset(self):
        self._history = deque(maxlen=self.history_len)
        self._last_time = None

    def _xy(self, coord):
        return ((float(coord[0]) - self.x0) / self.xspan, (float(coord[1]) - self.y0) / self.yspan)

    def _cell(self, coord):
        x, y = self._xy(coord)
        return (
            min(max(int(np.floor(y * self.h)), 0), self.h - 1),
            min(max(int(np.floor(x * self.w)), 0), self.w - 1),
        )

    @staticmethod
    def _available(driver):
        return bool(driver.get("on_duty", True)) and not bool(driver.get("departed", False))

    def _candidate_mask(self, orders):
        """Mirror cancellation at the observation clock before float32 encoding.

        RideGym supplies raw ``waiting_time = time - request_time`` in its
        pending-order snapshot. Its cancellation rule is strict ``> timeout``;
        an order exactly at the timeout is still eligible. Feature ``max_wait``
        is a saved normalization scale, not the live environment's timeout.
        Current RideGym snapshots omit status, so list membership establishes
        pending status; an explicit status from an extended adapter must agree.
        """
        timeout = self.bm.order_timeout
        return np.asarray(
            [
                getattr(order.get("status", "pending"), "value", order.get("status", "pending"))
                == "pending"
                and (timeout is None or float(order["waiting_time"]) <= timeout)
                for order in orders
            ],
            dtype=bool,
        )

    def _driver(self, driver, time):
        x, y = self._xy(driver["location"])
        status = np.zeros(4, dtype=np.float32)
        names = ("idle", "to_pickup", "to_dropoff", "relocating")
        status[names.index(driver["status"])] = 1.0
        norm = self._cfg["max_capacity"]
        committed = float(driver["committed_passengers"])
        free = float(driver["capacity"]) - committed
        return np.asarray(
            [
                x,
                y,
                *status,
                free / norm,
                float(driver["onboard_passengers"]) / norm,
                committed / norm,
                float(time) / self._cfg["horizon"],
            ],
            dtype=np.float32,
        )

    def _order(self, order):
        return np.asarray(
            [
                *self._xy(order["origin"]),
                *self._xy(order["destination"]),
                float(order["num_passengers"]) / self._cfg["max_capacity"],
                float(order["waiting_time"]) / self._cfg["max_wait"],
                0.0,
            ],
            dtype=np.float32,
        )

    def _task_token(self, task):
        eta = task.get("eta")
        kind = task.get("kind")
        flag = (
            float(kind == "dropoff")
            if kind is not None
            else float(bool(task.get("onboard", False)))
        )
        return np.asarray(
            [
                *self._xy(task["origin"]),
                *self._xy(task["destination"]),
                float(task["num_passengers"]) / self._cfg["max_capacity"],
                flag,
                0.0 if eta is None else float(eta) / self._cfg["horizon"],
            ],
            dtype=np.float32,
        )

    def _pickup_gate(self, drivers, orders):
        n, m = len(drivers), len(orders)
        gate = np.ones((n, m), dtype=bool)
        threshold = self.bm.pickup_distance_threshold
        if threshold is None or not n or not m:
            return gate
        if threshold < 0 or not np.isfinite(threshold):
            raise ValueError("pickup distance threshold must be finite and non-negative")
        geographic = self.bm.network_kind in ("osmnx", "nyc")
        if self.bm.pickup_distance_metric == "network":
            if self.network is None:
                raise ValueError("network pickup gate requires a road network")
            limit = threshold * (1000.0 if geographic else 1.0)
            for i, driver in enumerate(drivers):
                for j, order in enumerate(orders):
                    gate[i, j] = self.network.distance(driver["location"], order["origin"]) <= limit
        elif self.bm.pickup_distance_metric == "euclidean":
            # Gate uses the test environment's physical units, independently of
            # the checkpoint's feature normalization area.
            if geographic:
                bounds = getattr(self.network, "bounds", self.bm.area)
                lat = 0.5 * (bounds[1] + bounds[3])
                factors = np.array([111.0 * np.cos(np.radians(lat)), 111.0])
            else:
                factors = np.ones(2)
            locs = np.asarray([d["location"] for d in drivers], dtype=float)
            origins = np.asarray([o["origin"] for o in orders], dtype=float)
            delta = (locs[:, None, :] - origins[None, :, :]) * factors
            gate = np.square(delta).sum(-1) <= float(threshold) ** 2
        else:
            raise ValueError(f"unknown pickup distance metric {self.bm.pickup_distance_metric!r}")
        return gate

    def _driver_inputs(self, observations, time, env):
        n = len(observations)
        driver_features = (
            np.stack([self._driver(obs["self"], time) for obs in observations.values()])
            if n
            else np.empty((0, 10), np.float32)
        )
        # Resolve the current planner order against the public per-order details.
        tasks = []
        for did, obs in observations.items():
            driver = obs["self"]
            details = {o["order_id"]: o for o in driver["assigned_order_details"]}
            tasks.append(
                [dict(details[p.order_id], kind=p.kind) for p in env.drivers[did].task_points]
            )
        length = max([1] + [len(t) for t in tasks])
        driver_seq = np.zeros((n, length, 7), dtype=np.float32)
        driver_mask = np.zeros((n, length), dtype=bool)
        for i, row in enumerate(tasks):
            for j, task in enumerate(row):
                driver_seq[i, j] = self._task_token(task)
                driver_mask[i, j] = True
        return driver_features, driver_seq, driver_mask

    def encode(self, observations, env, *, finetune):
        driver_ids = list(observations)
        n = len(driver_ids)
        first = observations[driver_ids[0]] if n else {}
        pending = list(first.get("pending_orders", []))
        order_ids = [o["order_id"] for o in pending]
        if len(set(order_ids)) != len(order_ids):
            raise ValueError("duplicate pending order IDs")
        time = float(first.get("time", 0.0))
        candidates = self._candidate_mask(pending)
        drivers = [observations[did]["self"] for did in driver_ids]
        m = len(pending)
        driver_features, driver_seq, driver_mask = self._driver_inputs(observations, time, env)
        order_features = (
            np.stack([self._order(o) for o in pending]) if m else np.empty((0, 7), np.float32)
        )
        available = np.array([self._available(d) for d in drivers], dtype=bool)
        free = np.array([float(d["capacity"]) - float(d["committed_passengers"]) for d in drivers])
        party = np.array([float(o["num_passengers"]) for o in pending])
        legal = (free[:, None] >= party[None, :]) & available[:, None]
        legal &= candidates[None, :]
        legal &= self._pickup_gate(drivers, pending)
        frame = np.zeros((3, self.h, self.w), dtype=np.float32)
        for order in pending:
            row, col = self._cell(order["origin"])
            frame[0, row, col] += 1.0 / self._cfg["trip_count_scale"]
        for i, driver in enumerate(drivers):
            if available[i]:
                row, col = self._cell(driver["location"])
                frame[1, row, col] += 1.0 / self._cfg["vehicle_count_scale"]
                frame[2, row, col] += max(free[i], 0.0) / self._cfg["capacity_scale"]
        if self._last_time is not None and time < self._last_time:
            self.reset()
        if self._last_time == time and self._history:
            self._history[-1] = frame
        else:
            self._history.append(frame)
        self._last_time = time
        frames = list(reversed(self._history))
        frames += [np.zeros_like(frame) for _ in range(self.history_len - len(frames))]
        global_map = np.concatenate([self._static, *frames], axis=0).astype(np.float32)
        remaining = max(0, int(np.ceil((self.bm.horizon - time) / self.bm.dt - 1e-9)))
        state = State(
            driver_features,
            driver_seq,
            driver_mask,
            order_features,
            legal,
            global_map,
            driver_ids,
            order_ids,
            remaining,
        )
        if finetune:
            from .routes import route_features

            state.routes = route_features(env, state)
        return state
