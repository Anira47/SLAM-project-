"""
src/rrt_star_planner.py
RRT* (asymptotically optimal RRT) global path planner for 2D grid cost maps.

Compared with plain RRT, every new node
  1. picks the cheapest PARENT among its neighbours (not just the nearest node), and
  2. REWIRES neighbours onto itself when that makes their path cheaper,
and the search keeps refining the path for `refine_iters` iterations after the first solution.
Same constructor keywords as before (step_size, max_iter, search_radius) so old tests still run.
"""

import time
import numpy as np
from src.rrt_planner import SamplingPlannerBase


class RRTStarPlanner(SamplingPlannerBase):
    name = "RRT*"

    def __init__(self, cost_map, step_size=3.0, max_iter=3000, search_radius=8.0,
                 goal_sample_rate=0.10, refine_iters=600, seed=None):
        super().__init__(cost_map, step_size, max_iter, goal_sample_rate, seed)
        self.search_radius = float(search_radius)   # neighbour radius in grid cells
        self.refine_iters = int(refine_iters)       # extra iterations after the first solution

    @staticmethod
    def _propagate(parent, cost, n, root, delta):
        """Push a cost change down to every descendant of `root`."""
        stack = [root]
        while stack:
            k = stack.pop()
            kids = np.where(parent[:n] == k)[0]
            if len(kids):
                cost[kids] += delta
                stack.extend(kids.tolist())

    def plan(self, start_idx, goal_idx):
        t0 = time.perf_counter()
        self.last_stats = {"success": False, "iterations": 0, "nodes": 1, "time_s": 0.0,
                           "first_solution_iter": None}
        if not self._is_valid(start_idx) or not self._is_valid(goal_idx):
            print("RRT* Error: start or goal is invalid / inside an obstacle.")
            return None

        start = np.asarray(start_idx, dtype=float)
        goal = np.asarray(goal_idx, dtype=float)
        size = self.max_iter + 2
        pos = np.empty((size, 2))
        parent = np.full(size, -1, dtype=int)
        cost = np.zeros(size)
        pos[0] = start
        n = 1
        r2 = self.search_radius ** 2
        first_it = None
        it = 0

        for it in range(1, self.max_iter + 1):
            sample = self._sample(goal)
            d2_all = np.sum((pos[:n] - sample) ** 2, axis=1)
            nearest = int(np.argmin(d2_all))
            new = self._steer(pos[nearest], sample)
            if not self._segment_free(pos[nearest], new):
                continue

            # --- choose the cheapest collision-free parent among the neighbours ---
            d2 = np.sum((pos[:n] - new) ** 2, axis=1)
            near = np.where(d2 <= r2)[0]
            dist_near = np.sqrt(d2[near])
            cand = cost[near] + dist_near
            best_parent = nearest
            best_cost = cost[nearest] + float(np.linalg.norm(new - pos[nearest]))
            for k in np.argsort(cand):
                if cand[k] >= best_cost:
                    break
                if self._segment_free(pos[near[k]], new):
                    best_parent, best_cost = int(near[k]), float(cand[k])
                    break

            idx = n
            pos[idx] = new
            parent[idx] = best_parent
            cost[idx] = best_cost
            n += 1

            # --- rewire neighbours through the new node if that is cheaper ---
            for k, j in enumerate(near):
                if j == best_parent:
                    continue
                new_cost = best_cost + dist_near[k]
                if new_cost < cost[j] - 1e-9 and self._segment_free(new, pos[j]):
                    delta = new_cost - cost[j]
                    parent[j] = idx
                    cost[j] = new_cost
                    self._propagate(parent, cost, n, int(j), delta)

            if (first_it is None and np.linalg.norm(new - goal) <= self.step_size
                    and self._segment_free(new, goal)):
                first_it = it
            if first_it is not None and it - first_it >= self.refine_iters:
                break

        # --- best connection to the goal over ALL nodes (costs may have improved by rewiring) ---
        near_goal = np.where(np.sum((pos[:n] - goal) ** 2, axis=1) <= self.step_size ** 2)[0]
        best_idx, best_total = None, float("inf")
        for j in near_goal:
            total = cost[j] + float(np.linalg.norm(goal - pos[j]))
            if total < best_total and self._segment_free(pos[j], goal):
                best_idx, best_total = int(j), total

        self.last_stats.update(iterations=it, nodes=n, time_s=time.perf_counter() - t0,
                               first_solution_iter=first_it)
        if best_idx is None:
            print("RRT* failed to reach the goal within max iterations.")
            return None
        self.last_stats["success"] = True
        return self._build_path(pos, parent, best_idx, goal)