"""
src/rrt_planner.py
Plain RRT (Rapidly-exploring Random Tree) global planner for 2D grid cost maps,
plus path helpers (shortcut smoothing + densify) shared with RRT*.

Positions are (x, z) grid coordinates (floats allowed). A cell is occupied when
cost_map[z, x] > 0, exactly like the A* planner and the DWA collision check.
"""

import time
import numpy as np


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------
def segment_is_free(cost_map, p1, p2, step=0.1, margin=0.1):
    """True if the straight segment p1->p2 only touches free cells.

    The segment is sampled every `step` cells, and each sample is also tested `margin` cells to
    its left/right/above/below, so a path can never graze the corner of a blocked cell."""
    h, w = cost_map.shape
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    n = max(1, int(np.ceil(np.linalg.norm(p2 - p1) / step)))
    t = np.linspace(0.0, 1.0, n + 1)
    x = p1[0] + t * (p2[0] - p1[0])
    z = p1[1] + t * (p2[1] - p1[1])
    offsets = [(0.0, 0.0)] if margin <= 0 else [(0, 0), (margin, 0), (-margin, 0), (0, margin), (0, -margin)]
    for ox, oz in offsets:
        xs = np.rint(x + ox).astype(int)
        zs = np.rint(z + oz).astype(int)
        if xs.min() < 0 or zs.min() < 0 or xs.max() >= w or zs.max() >= h:
            return False
        if np.any(cost_map[zs, xs] > 0):
            return False
    return True


def shortcut_path(path, cost_map):
    """Greedy line-of-sight shortcutting: from each waypoint jump to the farthest one it can see."""
    if len(path) < 3:
        return [tuple(p) for p in path]
    out = [tuple(path[0])]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not segment_is_free(cost_map, path[i], path[j]):
            j -= 1
        out.append(tuple(path[j]))
        i = j
    return out


def densify_path(path, max_gap=1.0):
    """Insert points so consecutive waypoints are at most `max_gap` cells apart.
    (Dense waypoints matter: the navigator looks for obstacles near *waypoints*.)"""
    out = [tuple(path[0])]
    for a, b in zip(path[:-1], path[1:]):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / max_gap)))
        for k in range(1, n + 1):
            out.append(tuple(a + (b - a) * k / n))
    return out


def smooth_and_densify(path, cost_map, max_gap=1.0):
    return densify_path(shortcut_path(path, cost_map), max_gap)


def path_length(path):
    """Length of a grid path in cells."""
    p = np.asarray(path, dtype=float)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0


# ----------------------------------------------------------------------
# Base class + plain RRT
# ----------------------------------------------------------------------
class SamplingPlannerBase:
    def __init__(self, cost_map, step_size=3.0, max_iter=3000, goal_sample_rate=0.10, seed=None):
        self.cost_map = np.asarray(cost_map)
        self.height, self.width = self.cost_map.shape
        self.step_size = float(step_size)
        self.max_iter = int(max_iter)
        self.goal_sample_rate = float(goal_sample_rate)
        self.rng = np.random.default_rng(seed)
        self.last_stats = {}
        # Sample only FREE cells. On a map with narrow corridors, sampling the whole rectangle
        # wastes almost every sample inside walls.
        self._free_cells = np.argwhere(self.cost_map == 0)[:, ::-1].astype(float)  # (x, z)

    def _is_valid(self, pos):
        x, z = int(round(pos[0])), int(round(pos[1]))
        return 0 <= x < self.width and 0 <= z < self.height and self.cost_map[z, x] == 0

    def _sample(self, goal):
        if self.rng.random() < self.goal_sample_rate:
            return goal
        return self._free_cells[self.rng.integers(len(self._free_cells))]

    def _steer(self, frm, to):
        d = to - frm
        dist = float(np.linalg.norm(d))
        if dist <= self.step_size:
            return to.copy()
        return frm + d / dist * self.step_size

    def _segment_free(self, a, b):
        return segment_is_free(self.cost_map, a, b)

    @staticmethod
    def _build_path(pos, parent, last_idx, goal):
        path = []
        k = last_idx
        while k != -1:
            path.append((float(pos[k][0]), float(pos[k][1])))
            k = int(parent[k])
        path.reverse()
        path.append((float(goal[0]), float(goal[1])))
        return path


class RRTPlanner(SamplingPlannerBase):
    """Plain RRT: grow a random tree, return the FIRST path that reaches the goal (fast, not optimal)."""
    name = "RRT"

    def plan(self, start_idx, goal_idx):
        t0 = time.perf_counter()
        self.last_stats = {"success": False, "iterations": 0, "nodes": 1, "time_s": 0.0}
        if not self._is_valid(start_idx) or not self._is_valid(goal_idx):
            print("RRT Error: start or goal is invalid / inside an obstacle.")
            return None

        start = np.asarray(start_idx, dtype=float)
        goal = np.asarray(goal_idx, dtype=float)
        pos = np.empty((self.max_iter + 2, 2))
        parent = np.full(self.max_iter + 2, -1, dtype=int)
        pos[0] = start
        n = 1

        if np.linalg.norm(goal - start) <= self.step_size and self._segment_free(start, goal):
            self.last_stats.update(success=True, time_s=time.perf_counter() - t0)
            return [(float(start[0]), float(start[1])), (float(goal[0]), float(goal[1]))]

        for it in range(1, self.max_iter + 1):
            sample = self._sample(goal)
            nearest = int(np.argmin(np.sum((pos[:n] - sample) ** 2, axis=1)))
            new = self._steer(pos[nearest], sample)
            if not self._segment_free(pos[nearest], new):
                continue
            pos[n] = new
            parent[n] = nearest
            n += 1
            if np.linalg.norm(new - goal) <= self.step_size and self._segment_free(new, goal):
                path = self._build_path(pos, parent, n - 1, goal)
                self.last_stats.update(success=True, iterations=it, nodes=n,
                                       time_s=time.perf_counter() - t0)
                return path

        self.last_stats.update(iterations=self.max_iter, nodes=n, time_s=time.perf_counter() - t0)
        print("RRT failed to reach the goal within max iterations.")
        return None