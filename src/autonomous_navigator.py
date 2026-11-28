"""
src/autonomous_navigator.py
Master Integration Module for Visual SLAM Autonomous Navigation.

Includes dynamic-obstacle RE-PLANNING: when an unexpected obstacle sits on the
global path, A* is re-run from the robot's current position with the obstacle
stamped into the cost map, so the robot drives around it instead of freezing.
"""

import numpy as np
from src.map_representation import MapRepresentation
from scipy.ndimage import binary_dilation
from src.astar_planner import AStarPlanner
from src.rrt_planner import RRTPlanner, smooth_and_densify
from src.rrt_star_planner import RRTStarPlanner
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
    PLANNERS = ("astar", "rrt", "rrt_star")

    def __init__(self, resolution=0.05, dwa_config=None, pp_config=None,
                 planner="astar", planner_kwargs=None, seed=None, planner_fallback=True):
        """planner: "astar" | "rrt" | "rrt_star"  (global path planner, also used for re-planning).
        planner_kwargs: extra settings for RRT / RRT*, e.g. {"max_iter": 4000, "step_size": 3}.
        seed: makes RRT / RRT* reproducible (None = different random tree every run).
        planner_fallback: if RRT / RRT* fail to find a path, fall back to A* instead of giving up."""
        if planner not in self.PLANNERS:
            raise ValueError(f"planner must be one of {self.PLANNERS}, got {planner!r}")
        self.state = AutonomousState.INIT
        self.resolution = resolution
        self.planner_type = planner
        self.planner_kwargs = dict(planner_kwargs or {})
        self.seed = seed
        self.planner_fallback = planner_fallback
        self.last_planner_stats = {}
        self._planner_calls = 0
        # RRT / RRT* take straight-line shortcuts that hug wall corners. First plan on a map where
        # walls are this many cells fatter (clear of the walls); only if that leaves no route, use
        # the normal map.
        self.sampling_wall_clearance_cells = (1, 0)

        # --- stuck recovery: if the robot stops making progress, plan a fresh path from where it is ---
        self.stall_window_steps = 30        # look back this many steps (3 s at dt = 0.1)
        self.stall_min_progress = 0.03      # metres it must have moved in that window
        self.max_recoveries = 2             # then fall back to A* for the rest of the run
        self.recovery_count = 0
        self._pose_history = []
        self._steps_since_recovery = 0
        self.spin_steps = 15                # in-place spin of ~50 deg (0.6 rad/s for 1.5 s)
        self.spin_rate = 0.6
        self._spin_left = 0
        self._spin_dir = 1.0
        self.max_spin_recoveries = 10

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

    def _plan_on(self, cm, start_grid, goal_grid):
        """Run the selected global planner on cost map `cm`. Returns a list of grid points or None."""
        if self.planner_type == "astar":
            return AStarPlanner(cm).plan(start_grid, goal_grid)

        cls = RRTPlanner if self.planner_type == "rrt" else RRTStarPlanner
        for extra in self.sampling_wall_clearance_cells:
            cm_p = np.array(cm, copy=True)
            if extra > 0:
                cm_p = binary_dilation(cm_p > 0, structure=np.ones((3, 3), bool),
                                       iterations=int(extra)).astype(cm.dtype)
                # keep the start / goal cells themselves usable
                for gx, gz in (start_grid, goal_grid):
                    if 0 <= gz < cm_p.shape[0] and 0 <= gx < cm_p.shape[1]:
                        cm_p[gz, gx] = 0
            call_seed = None if self.seed is None else self.seed + self._planner_calls
            self._planner_calls += 1
            planner = cls(cm_p, seed=call_seed, **self.planner_kwargs)
            path = planner.plan(start_grid, goal_grid)
            self.last_planner_stats = dict(planner.last_stats, wall_clearance_cells=extra)
            if path:
                # random trees zig-zag: straighten with line-of-sight shortcuts, then add dense waypoints
                return smooth_and_densify(path, cm_p)
        if self.planner_fallback:
            print(f"[PLANNER] {cls.name} found no path -> falling back to A*")
            return AStarPlanner(cm).plan(start_grid, goal_grid)
        return None

    def plan_global_path(self, start_metric, goal_metric):
        self.state = AutonomousState.PLANNING
        start_grid = self.metric_to_grid(start_metric)
        goal_grid = self.metric_to_grid(goal_metric)

        path_grid = self._plan_on(self.cost_map, start_grid, goal_grid)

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
            path_grid = self._plan_on(cm, start_grid, goal_grid)
            if path_grid:
                self.global_path_metric = self.grid_to_metric(path_grid)
                self.replan_count += 1
                return True
        return False

    # ------------------------------------------------------------------
    # Look-ahead target selection (corner-cutting protection)
    # ------------------------------------------------------------------
    def _line_is_free(self, p0, p1, tolerance_cells=0.35):
        """True if the straight segment p0->p1 stays on free cells of the cost map.

        `tolerance_cells`: the line may graze a blocked cell's edge by up to this many cells (the
        robot is never exactly on the path; a 1-2 cm drift must not make a clear target look
        blocked). Cutting deeper around a real corner is still rejected."""
        h, w = self.cost_map.shape
        n = max(2, int(np.ceil(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (self.resolution * 0.5))))
        offsets = [(0.0, 0.0), (tolerance_cells, 0.0), (-tolerance_cells, 0.0),
                   (0.0, tolerance_cells), (0.0, -tolerance_cells)]
        for t in np.linspace(0.0, 1.0, n + 1):
            x = p0[0] + t * (p1[0] - p0[0])
            z = p0[1] + t * (p1[1] - p0[1])
            gx0, gz0 = self.metric_to_grid((x, z))
            ok = False
            for ox, oz in offsets:
                gx, gz = int(round(gx0 + ox)), int(round(gz0 + oz))
                if 0 <= gx < w and 0 <= gz < h and self.cost_map[gz, gx] == 0:
                    ok = True
                    break
            if not (0 <= gx0 < w and 0 <= gz0 < h) or not ok:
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

    def find_bypassable_waypoint(self, path=None, lead_waypoints=12, comfort=0.12, rng=None,
                                 min_edge_distance=None):
        """Index of a waypoint on `path` where an obstacle can be driven around with a COMFORTABLE
        detour (A* still finds a route when the obstacle is made `comfort` metres bigger).
        Requiring that spare room keeps the obstacle out of gaps that A* can barely squeeze through
        but DWA cannot actually drive. Falls back to less spare room, then None if every spot would
        block a narrow passage.
        rng=None  -> the valid spot closest to the middle of the path.
        rng=<np.random.Generator> -> a random valid spot (used by the random-scenario test).
        min_edge_distance: the obstacle stays at least this far (m, along the path) from the start
        and from the goal - otherwise the robot would START inside the obstacle's keep-out zone.
        Default: keep-out radius + 0.3 m."""
        path = self.global_path_metric if path is None else path
        goal_grid = self.metric_to_grid(path[-1])
        mid = len(path) // 2
        if min_edge_distance is None:
            min_edge_distance = self._required_clearance() + 0.3
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.asarray(path, float), axis=0).T))])
        order = sorted((k for k in range(2, len(path) - 3)
                        if arc[k] >= min_edge_distance and arc[-1] - arc[k] >= min_edge_distance),
                       key=lambda k: abs(k - mid))
        for extra in (comfort, comfort / 2.0, 0.0):
            valid = []
            for i in order:
                cm = self._stamp_obstacles([path[i]], self._required_clearance() + extra)
                start = self._nearest_free(cm, self.metric_to_grid(path[max(0, i - lead_waypoints)]))
                # A*: deterministic "does a detour exist?" test
                if start and AStarPlanner(cm).plan(start, goal_grid):
                    valid.append(i)
                    if rng is None:
                        return i
            if valid:
                return int(rng.choice(valid))
        return None

    # ------------------------------------------------------------------
    def _check_stall_and_recover(self, current_state, dynamic_obstacles):
        """If the robot has barely moved for `stall_window_steps`, re-plan from its current pose.
        RRT / RRT* build a different random tree each time, which usually solves it; after
        `max_recoveries` failed attempts the navigator switches to A* for the rest of the run."""
        self._pose_history.append((float(current_state[0]), float(current_state[1])))
        self._steps_since_recovery += 1
        if len(self._pose_history) > self.stall_window_steps:
            self._pose_history.pop(0)
        if (len(self._pose_history) < self.stall_window_steps
                or self._steps_since_recovery < self.stall_window_steps):
            return
        moved = np.hypot(self._pose_history[-1][0] - self._pose_history[0][0],
                         self._pose_history[-1][1] - self._pose_history[0][1])
        if moved >= self.stall_min_progress:
            return
        if self.recovery_count >= self.max_spin_recoveries:
            return
        self._steps_since_recovery = 0
        self.recovery_count += 1

        # 1) spin in place (alternating direction): frees the robot from heading traps where it
        #    faces straight along a line that clips a wall corner
        self._spin_left = self.spin_steps
        self._spin_dir = 1.0 if self.recovery_count % 2 == 1 else -1.0

        # 2) random planners: also grow a fresh random tree from the current pose
        if self.planner_type != "astar":
            if self.recovery_count > self.max_recoveries:
                print(f"[RECOVERY] still stuck after {self.max_recoveries} re-plans -> switching to A*")
                self.planner_type = "astar"
            else:
                print(f"[RECOVERY] robot stuck -> spin + re-plan with a new random tree "
                      f"({self.recovery_count}/{self.max_recoveries})")
            self.replan_around_obstacles(current_state, dynamic_obstacles)
        else:
            print(f"[RECOVERY] robot stuck -> spinning in place ({self.recovery_count})")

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

        self._check_stall_and_recover(current_state, dynamic_obstacles)

        target_point = self._select_target(current_pose)

        final_goal = self.global_path_metric[-1]
        dist_to_goal = np.hypot(current_pose[0] - final_goal[0], current_pose[1] - final_goal[1])
        if dist_to_goal < self.pp_controller.goal_tolerance:
            self.state = AutonomousState.GOAL_REACHED
            return 0.0, 0.0

        if self._spin_left > 0:
            self._spin_left -= 1
            return 0.0, self._spin_dir * self.spin_rate

        best_u, _ = self.dwa_planner.plan(
            current_state, target_point, dynamic_obstacles,
            cost_map=self.cost_map, map_extents=self.map_extents, resolution=self.resolution
        )

        v, omega = best_u
        return v, omega