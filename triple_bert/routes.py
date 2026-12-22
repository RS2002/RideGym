"""Estimate service beyond solo travel and signed detour from current routes.

These features start at the observed position (snapped on graph networks).
They are estimates, including for a driver partway along a directed edge.
No candidate is dispatched and no future orders are inspected.
"""

from collections import defaultdict

import numpy as np

from ride_gym.routing import GreedyInsertionPlanner, TaskPoint


def route_features(env, state):
    """Return a dense grid in tens of minutes with a zero dummy column."""
    n, m = state.legal.shape
    features = np.zeros((n, m + 1, 2), dtype=np.float32)
    if not state.legal.any():
        return features
    if hasattr(env.network, "_dist_m") and type(env.planner) is GreedyInsertionPlanner:
        _graph_routes(env, state, features)
    else:
        _planner_routes(env, state, features)
    return features


def _planner_routes(env, state, features):
    for i, j in zip(*np.nonzero(state.legal)):
        driver = env.drivers[state.driver_ids[i]]
        oid = state.order_ids[j]
        order = env.orders[oid]
        network = env._driver_network(driver)
        stops = [
            *driver.task_points,
            TaskPoint("pickup", oid, order.origin),
            TaskPoint("dropoff", oid, order.destination),
        ]
        _, times = env.planner.plan_with_times(driver.location, stops, network)
        solo = network.travel_time(network.distance(order.origin, order.destination))
        service = max(0.0, env.time + times[oid]["dropoff"] - order.request_time)
        detour = sum(
            times[k]["dropoff"] - env.orders[k].eta
            for k in driver.assigned_orders
            if env.orders[k].eta is not None and k in times
        )
        features[i, j] = ((service - solo) / 10, detour / 10)


def _graph_routes(env, state, features):
    """Batch nearest-feasible-stop decisions for equal-length routes."""
    network = env.network
    snap = network.snap
    distance = network._dist_m
    orders = [env.orders[oid] for oid in state.order_ids]
    origin = np.array([snap(o.origin) for o in orders])
    destination = np.array([snap(o.destination) for o in orders])
    requested = np.array([o.request_time for o in orders])
    groups = defaultdict(list)
    for i in np.flatnonzero(state.legal.any(axis=1)):
        groups[len(env.drivers[state.driver_ids[i]].task_points)].append(i)

    for size, group in groups.items():
        drivers = [env.drivers[state.driver_ids[i]] for i in group]
        start = np.array([snap(d.location) for d in drivers])
        speed = np.array([env._driver_speed(d) for d in drivers])
        locations = np.empty((len(group), size + 2), dtype=int)
        # The final, always-visited slot denotes no pickup prerequisite.
        requires = np.full_like(locations, size + 2)
        requires[:, -1] = size
        drops = np.zeros((len(group), size), dtype=int)
        old_eta = np.zeros_like(drops, dtype=float)
        for row, driver in enumerate(drivers):
            pickup = {p.order_id: k for k, p in enumerate(driver.task_points) if p.kind == "pickup"}
            drop = {}
            for k, point in enumerate(driver.task_points):
                locations[row, k] = snap(point.location)
                if point.kind == "dropoff":
                    requires[row, k] = pickup.get(point.order_id, size + 2)
                    drop[point.order_id] = k
            for k, oid in enumerate(driver.assigned_orders):
                if oid in drop and env.orders[oid].eta is not None:
                    drops[row, k] = drop[oid] + 1
                    old_eta[row, k] = env.orders[oid].eta

        rows, columns = np.nonzero(state.legal[group])
        group = np.asarray(group)
        for offset in range(0, len(rows), 16384):
            r = rows[offset : offset + 16384]
            j = columns[offset : offset + 16384]
            stops = locations[r]
            stops[:, -2] = origin[j]
            stops[:, -1] = destination[j]
            arrivals = _arrival_times(distance, start[r], speed[r], stops, requires[r])
            solo = distance[origin[j], destination[j]] / speed[r]
            service = np.maximum(0.0, env.time + arrivals[:, -1] - requested[j])
            features[group[r], j, 0] = (service - solo) / 10
            # Drop index zero denotes padding with zero arrival and ETA.
            times = np.take_along_axis(arrivals, drops[r], axis=1)
            features[group[r], j, 1] = (times - old_eta[r]).sum(axis=1) / 10


def _arrival_times(distance, current, speed, stops, requires):
    count, width = stops.shape
    rows = np.arange(count)
    elapsed = np.zeros(count)
    arrivals = np.zeros((count, width + 1))
    visited = np.zeros_like(arrivals, dtype=bool)
    visited[:, -1] = True
    for _ in range(width):
        feasible = ~visited[:, :width] & np.take_along_axis(visited, requires, axis=1)
        costs = np.where(feasible, distance[current[:, None], stops], np.inf)
        # argmin chooses the first stop in planner order on distance ties.
        chosen = costs.argmin(axis=1)
        elapsed += costs[rows, chosen] / speed
        arrivals[rows, chosen + 1] = elapsed
        current = stops[rows, chosen]
        visited[rows, chosen] = True
    if not np.isfinite(elapsed).all():
        raise ValueError("Unreachable stop in dispatch route")
    return arrivals
