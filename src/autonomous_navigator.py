"""
src/autonomous_navigator.py
Master Integration Module for Visual SLAM Autonomous Navigation.

Includes dynamic-obstacle RE-PLANNING: when an unexpected obstacle sits on the
global path, A* is re-run from the robot's current position with the obstacle
stamped into the cost map, so the robot drives around it instead of freezing.
"""

import numpy as np
from src.map_representation import MapRepresentation
from src.astar_planner import AStarPlanner
from src.local_planner_dwa import DWAPlanner
from src.motion_controller import PurePursuitController

class AutonomousState:
    INIT = 0
    MAPPING = 1
    PLANNING = 2
    NAVIGATING = 3
    GOAL_REACHED = 4
    FAILED = 5

class AutonomousNavigator:
    def __init__(self, resolution=0.05, dwa_config=None, pp_config=None):
        self.state = AutonomousState.INIT
        self.resolution = resolution

        self.dwa_planner = DWAPlanner(dwa_config)
        self.pp_controller = PurePursuitController(pp_config)

        self.cost_map = None
        self.map_extents = [0.0, 0.0, 0.0, 0.0]
        self.global_path_metric = []

        # --- Dynamic obstacle re-planning settings ---
        self.replan_horizon = 1.5     # only react to obstacles this close to the robot (m)
        self.replan_margins = (0.05, 0.02, 0.0)  # extra clearance to try, comfortable -> tight
        self.replan_count = 0
        self.last_replan_failed = False

    # ------------------------------------------------------------------
    def grid_to_metric(self, path_grid):
        min_x, _, min_z, _ = self.map_extents
        return [[(p[0] * self.resolution) + min_x, (p[1] * self.resolution) + min_z] for p in path_grid]

    def metric_to_grid(self, metric_pos):
        min_x, _, min_z, _ = self.map_extents
        # round(), not int(): stable against floating point drift.
        grid_x = int(round((metric_pos[0] - min_x) / self.resolution))
        grid_z = int(round((metric_pos[1] - min_z) / self.resolution))
        return (grid_x, grid_z)

    def build_map(self, points_3d, inflation_radius=0.20):
        self.state = AutonomousState.MAPPING
        mapper = MapRepresentation(resolution=self.resolution, inflation_radius=inflation_radius)
        obstacles = mapper.extract_ground_plane(points_3d, y_threshold=0.3)

        occupancy_grid, extents = mapper.generate_occupancy_grid(obstacles)
        self.map_extents = extents
        self.cost_map = mapper.generate_cost_map(occupancy_grid)

        return self.cost_map

    def plan_global_path(self, start_metric, goal_metric):
        self.state = AutonomousState.PLANNING
        start_grid = self.metric_to_grid(start_metric)
        goal_grid = self.metric_to_grid(goal_metric)

        planner = AStarPlanner(self.cost_map)
        path_grid = planner.plan(start_grid, goal_grid)

        if not path_grid:
            self.state = AutonomousState.FAILED
            print(f"Global Planning Failed! Start Grid: {start_grid}, Goal Grid: {goal_grid}")
            return None

        self.global_path_metric = self.grid_to_metric(path_grid)
        return self.global_path_metric

    # ------------------------------------------------------------------
    # Dynamic obstacle handling
    # ------------------------------------------------------------------
    def _required_clearance(self):
        """Centre-to-centre distance the DWA planner needs to accept a trajectory."""
        d = self.dwa_planner
        return d.robot_radius + d.obstacle_radius + d.safety_margin

    def _stamp_obstacles(self, obstacles, radius_m):
        """Copy of the cost map with every cell whose centre is within radius_m of an obstacle blocked."""
        cm = self.cost_map.copy()
        h, w = cm.shape
        min_x, _, min_z, _ = self.map_extents
        xs = min_x + np.arange(w) * self.resolution
        zs = min_z + np.arange(h) * self.resolution
        X, Z = np.meshgrid(xs, zs)
        for obs in np.asarray(obstacles, dtype=float).reshape(-1, 2):
            cm[np.hypot(X - obs[0], Z - obs[1]) <= radius_m] = 1
        return cm

    def _path_blocked(self, pose, obstacles, clearance):
        """True if a nearby obstacle is within `clearance` of the remaining path."""
        path = self.global_path_metric
        obs_arr = np.asarray(obstacles, dtype=float).reshape(-1, 2)
        if not path or obs_arr.size == 0:
            return False
        path_arr = np.asarray(path, dtype=float)
        start_idx = int(np.argmin(np.hypot(path_arr[:, 0] - pose[0], path_arr[:, 1] - pose[1])))
        remaining = path_arr[start_idx:]
        for obs in obs_arr:
            if np.hypot(pose[0] - obs[0], pose[1] - obs[1]) > self.replan_horizon:
                continue  # too far away to matter yet
            if np.any(np.hypot(remaining[:, 0] - obs[0], remaining[:, 1] - obs[1]) <= clearance):
                return True
        return False

    @staticmethod
    def _nearest_free(cm, cell, max_search=6):
        """Nearest free cell to `cell` (the robot may sit on an inflated edge)."""
        x0, z0 = cell
        h, w = cm.shape
        best, best_d = None, 1e9
        for dz in range(-max_search, max_search + 1):
            for dx in range(-max_search, max_search + 1):
                x, z = x0 + dx, z0 + dz
                if 0 <= x < w and 0 <= z < h and cm[z, x] == 0:
                    d = dx * dx + dz * dz
                    if d < best_d:
                        best, best_d = (x, z), d
        return best

    def replan_around_obstacles(self, current_state, obstacles):
        """Re-run A* from the robot's position with obstacles stamped into the map."""
        goal_grid = self.metric_to_grid(self.global_path_metric[-1])
        for margin in self.replan_margins:
            cm = self._stamp_obstacles(obstacles, self._required_clearance() + margin)
            start_grid = self._nearest_free(cm, self.metric_to_grid(current_state[:2]))
            if start_grid is None:
                continue
            path_grid = AStarPlanner(cm).plan(start_grid, goal_grid)
            if path_grid:
                self.global_path_metric = self.grid_to_metric(path_grid)
                self.replan_count += 1
                return True
        return False

    # ------------------------------------------------------------------
    # Look-ahead target selection (corner-cutting protection)
    # ------------------------------------------------------------------
    def _line_is_free(self, p0, p1):
        """True if the straight segment p0->p1 stays on free cells of the cost map."""
        h, w = self.cost_map.shape
        n = max(2, int(np.ceil(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (self.resolution * 0.5))))
        for t in np.linspace(0.0, 1.0, n + 1):
            gx, gz = self.metric_to_grid((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
            if not (0 <= gx < w and 0 <= gz < h) or self.cost_map[gz, gx] > 0:
                return False
        return True

    def _select_target(self, pose):
        """Pure-pursuit look-ahead point, pulled back along the path until the robot can
        drive to it in a straight line without crossing a wall. Without this the target
        can sit around a corner and DWA 'parks' because every forward arc clips the wall."""
        path = np.asarray(self.global_path_metric, dtype=float)
        d = np.hypot(path[:, 0] - pose[0], path[:, 1] - pose[1])
        closest = int(np.argmin(d))
        cand = len(path) - 1
        for i in range(closest, len(path)):
            if d[i] >= self.pp_controller.lookahead_distance:
                cand = i
                break
        for j in range(cand, closest, -1):
            if self._line_is_free(pose[:2], path[j]):
                return path[j].tolist()
        return path[min(closest + 1, len(path) - 1)].tolist()

    def find_bypassable_waypoint(self, path=None, lead_waypoints=12):
        """Index of the waypoint closest to the middle of `path` where an obstacle can still be
        driven around (A* finds a detour). Returns None if every spot would block a narrow passage.
        Useful for placing a test obstacle where avoiding it is physically possible."""
        path = self.global_path_metric if path is None else path
        goal_grid = self.metric_to_grid(path[-1])
        mid = len(path) // 2
        for i in sorted(range(2, len(path) - 3), key=lambda k: abs(k - mid)):
            for margin in self.replan_margins:
                cm = self._stamp_obstacles([path[i]], self._required_clearance() + margin)
                start = self._nearest_free(cm, self.metric_to_grid(path[max(0, i - lead_waypoints)]))
                if start and AStarPlanner(cm).plan(start, goal_grid):
                    return i
        return None

    # ------------------------------------------------------------------
    def navigate_step(self, current_state, dynamic_obstacles):
        self.state = AutonomousState.NAVIGATING
        current_pose = current_state[:3]

        # React to unexpected obstacles that block the current global path.
        # (After a successful re-plan the new path is strictly farther than
        # `_required_clearance()` from the obstacle, so this fires only once.)
        if not self.last_replan_failed and self._path_blocked(
                current_pose, dynamic_obstacles, clearance=self._required_clearance()):
            if self.replan_around_obstacles(current_state, dynamic_obstacles):
                print(f"[REPLAN] Obstacle on path -> detour with "
                      f"{len(self.global_path_metric)} waypoints")
            else:
                self.last_replan_failed = True
                print("[REPLAN] No detour exists around the obstacle (it blocks a narrow passage).")

        target_point = self._select_target(current_pose)

        final_goal = self.global_path_metric[-1]
        dist_to_goal = np.hypot(current_pose[0] - final_goal[0], current_pose[1] - final_goal[1])
        if dist_to_goal < self.pp_controller.goal_tolerance:
            self.state = AutonomousState.GOAL_REACHED
            return 0.0, 0.0

        best_u, _ = self.dwa_planner.plan(
            current_state, target_point, dynamic_obstacles,
            cost_map=self.cost_map, map_extents=self.map_extents, resolution=self.resolution
        )

        v, omega = best_u
        return v, omega