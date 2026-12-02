"""Provisional configuration-space search for simulated, fixed-jaw transit."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from planned_motion import PlanningError, checked_vector, trajectory


@dataclass(frozen=True)
class TransitPlan:
    waypoints: np.ndarray | None
    evidence: dict


class _Tree:
    def __init__(self, root):
        self.nodes = [root]
        self.parents = [-1]

    def branch(self, index):
        nodes = []
        while index >= 0:
            nodes.append(self.nodes[index])
            index = self.parents[index]
        return nodes[::-1]

    def extend(self, sample, clear):
        distances = np.linalg.norm(np.asarray(self.nodes)[:, :6] - sample[:6], axis=1)
        parent = int(np.argmin(distances))
        start = self.nodes[parent]
        distance = distances[parent]
        if distance < 1e-10:
            return parent, True
        reached = distance <= .18
        endpoint = sample if reached else start + (.18 / distance) * (sample - start)
        if not clear(start, endpoint):
            return None, False
        self.nodes.append(endpoint)
        self.parents.append(parent)
        return len(self.nodes) - 1, reached


def _search(start, goal, low, high, clear, seed, budget):
    """Search both ends and connect the trees using validated joint edges."""
    rng = np.random.default_rng(seed)
    local_low = np.maximum(low, np.minimum(start, goal) - .55)
    local_high = np.minimum(high, np.maximum(start, goal) + .55)
    first, second = _Tree(start), _Tree(goal)
    forward = True
    for trial in range(budget):
        if trial % 5 == 0:
            sample = second.nodes[0]
        else:
            limits = (low, high) if trial % 4 == 0 else (local_low, local_high)
            sample = np.r_[rng.uniform(limits[0][:6], limits[1][:6]), start[6]]
        node, _ = first.extend(sample, clear)
        if node is not None:
            reached = False
            while not reached:
                connection, reached = second.extend(first.nodes[node], clear)
                if connection is None:
                    break
            if reached:
                route = first.branch(node) + second.branch(connection)[-2::-1]
                return route if forward else route[::-1]
        first, second = second, first
        forward = not forward
    return None


def _shortcut(route, clear):
    simplified = [route[0]]
    index = 0
    while index < len(route) - 1:
        # Check each proposed shortcut in configuration space before retaining it.
        end = next((end for end in range(len(route) - 1, index + 1, -1)
                    if clear(route[index], route[end])), index + 1)
        simplified.append(route[end])
        index = end
    return simplified


def plan_transit(start, goal, low, high, is_clear, *, search, seed=0, max_steps=5400):
    """Try direct timing, then a bounded bidirectional RRT when requested.

    The scene callback takes a path including both endpoints. Search checks
    edges at a coarser resolution. The fully timed path is always rechecked.
    This planner has only been exercised with the simplified simulation checker.
    """
    started = perf_counter()
    start, goal, low, high = (checked_vector(value, (7,)) for value in (start, goal, low, high))
    endpoints = np.vstack((start, goal))
    if np.any(endpoints < low) or np.any(endpoints > high) or start[6] != goal[6]:
        raise PlanningError('transit requires in-limit endpoints and a fixed jaw opening')

    checks = dict(dense_path_checks=0, edge_checks=0, checked_samples=0)
    budget = 360

    def check(path):
        checks['checked_samples'] += len(path)
        return is_clear(path) is True

    def dense(points):
        checks['dense_path_checks'] += 1
        return check(np.vstack((start, points)))

    def edge(a, b):
        if checks['edge_checks'] >= budget:
            return False
        checks['edge_checks'] += 1
        steps = max(1, int(np.ceil(np.max(np.abs(b[:6] - a[:6])) / .01)))
        return check(np.linspace(a, b, steps + 1))

    direct = trajectory(start, goal)
    direct_clear = dense(direct)

    def result(status, points=None, route=None, raw=None, raw_steps=None):
        return TransitPlan(points, dict(
            status=status, direct_clear=direct_clear, planning_ms=1000 * (perf_counter() - started),
            direct_steps=len(direct), planned_steps=len(points) if points is not None else 0,
            raw_segments=len(raw) - 1 if raw is not None else None,
            raw_timed_steps=raw_steps,
            route_segments=len(route) - 1 if route is not None else None,
            joint_path_length_rad=float(np.linalg.norm(np.diff(np.array(route)[:, :6], axis=0), axis=1).sum())
            if route is not None else None, **checks))

    if direct_clear:
        if len(direct) > max_steps:
            return result('step_budget_exceeded')
        return result('direct', direct, endpoints, endpoints)
    if not search:
        return result('direct_blocked')
    if not edge(start, start) or not edge(goal, goal):
        return result('endpoint_blocked')
    raw = _search(start, goal, low, high, edge, seed, budget)
    if raw is None:
        return result('no_detour_found')
    route = _shortcut(raw, edge)
    raw_points = np.concatenate([trajectory(a, b) for a, b in zip(raw, raw[1:])])
    candidates = [(raw, raw_points)]
    if len(route) < len(raw):
        points = np.concatenate([trajectory(a, b) for a, b in zip(route, route[1:])])
        candidates.insert(0, (route, points))
    status = 'step_budget_exceeded'
    for candidate, points in candidates:
        if len(points) <= max_steps:
            if dense(points):
                return result('detour', points, candidate, raw, len(raw_points))
            status = 'detour_failed_dense_check'
    return result(status, route=route, raw=raw, raw_steps=len(raw_points))
