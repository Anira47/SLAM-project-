"""
src/local_planner_dwa.py
Dynamic Window Approach (DWA) local obstacle avoidance planner.
Pose convention: [x, z, heading, linear_velocity, angular_velocity].
Angles and angular velocities are in radians internally.
"""
import numpy as np


class DWAPlanner:
    def __init__(self, config=None):
        config = config or {}
        self.max_speed = float(config.get("max_speed", 0.12))
        self.min_speed = float(config.get("min_speed", 0.0))
        self.max_yawrate = np.radians(float(config.get("max_yawrate", 45.0)))
        self.max_accel = float(config.get("max_accel", 0.4))
        self.max_deltayawrate = np.radians(float(config.get("max_deltayawrate", 60.0)))
        self.v_resolution = float(config.get("v_resolution", 0.01))
        self.yaw_resolution = np.radians(float(config.get("yaw_resolution", 5.0)))
        self.dt = float(config.get("dt", 0.1))
        self.predict_time = float(config.get("predict_time", 4.0))
        self.to_goal_cost_gain = float(config.get("to_goal_cost_gain", 1.5))
        self.dist_cost_gain = float(config.get("dist_cost_gain", 2.0))
        self.obstacle_cost_gain = float(config.get("obstacle_cost_gain", 3.0))
        self.speed_cost_gain = float(config.get("speed_cost_gain", 0.2))
        self.progress_cost_gain = float(config.get("progress_cost_gain", 5.0))
        self.robot_radius = float(config.get("robot_radius", 0.15))
        self.obstacle_radius = float(config.get("obstacle_radius", 0.12))
        self.safety_margin = float(config.get("safety_margin", 0.05))
        self._last_warning = None

        if self.max_speed < self.min_speed:
            raise ValueError("max_speed must be >= min_speed")
        if min(self.dt, self.predict_time, self.v_resolution, self.yaw_resolution) <= 0:
            raise ValueError("dt, predict_time, v_resolution and yaw_resolution must be positive")
        if min(self.robot_radius, self.obstacle_radius, self.safety_margin) < 0:
            raise ValueError("Radii and safety_margin cannot be negative")
        if self.max_accel < 0 or self.max_deltayawrate < 0:
            raise ValueError("Acceleration limits cannot be negative")

    def calculate_dynamic_window(self, v, omega):
        """Return [v_min, v_max, omega_min, omega_max]."""
        v_min = max(self.min_speed, v - self.max_accel * self.dt)
        v_max = min(self.max_speed, v + self.max_accel * self.dt)
        w_min = max(-self.max_yawrate, omega - self.max_deltayawrate * self.dt)
        w_max = min(self.max_yawrate, omega + self.max_deltayawrate * self.dt)
        return [v_min, v_max, w_min, w_max]

    def predict_trajectory(self, x_init, v, omega):
        """Predict [x, z, heading] with exact constant-turn-rate integration."""
        pose = np.asarray(x_init[:3], dtype=float).copy()
        trajectory = [pose.copy()]
        steps = max(1, int(np.ceil(self.predict_time / self.dt)))
        step_dt = self.predict_time / steps

        for _ in range(steps):
            theta = pose[2]
            dtheta = omega * step_dt
            if abs(omega) < 1e-8:
                pose[0] += v * np.cos(theta) * step_dt
                pose[1] += v * np.sin(theta) * step_dt
            else:
                pose[0] += (v / omega) * (np.sin(theta + dtheta) - np.sin(theta))
                pose[1] += (v / omega) * (-np.cos(theta + dtheta) + np.cos(theta))
            pose[2] = np.arctan2(np.sin(theta + dtheta), np.cos(theta + dtheta))
            trajectory.append(pose.copy())
        return np.asarray(trajectory, dtype=float)

    def _static_collision(self, trajectory, cost_map, map_extents, resolution):
        """Check an inflated binary map (0=free, >0=occupied)."""
        if cost_map is None or map_extents is None:
            return False
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        grid = np.asarray(cost_map)
        if grid.ndim != 2 or grid.size == 0:
            raise ValueError("cost_map must be a non-empty 2D array")
        min_x, max_x, min_z, max_z = map(float, map_extents)
        height, width = grid.shape

        for pose in trajectory:
            x, z = float(pose[0]), float(pose[1])
            if x < min_x or x > max_x or z < min_z or z > max_z:
                return True
            gx = int(round((x - min_x) / resolution))
            gz = int(round((z - min_z) / resolution))
            if not (0 <= gx < width and 0 <= gz < height):
                return True
            if grid[gz, gx] > 0:
                return True
        return False

    def _obstacle_clearance(self, trajectory, obstacles):
        """Minimum centre distance minus robot and obstacle radii."""
        if obstacles is None:
            return float("inf")
        obs = np.asarray(obstacles, dtype=float)
        if obs.size == 0:
            return float("inf")
        if obs.size % 2 != 0:
            raise ValueError("Each dynamic obstacle must have x and z coordinates")
        obs = obs.reshape(-1, 2)
        positions = np.asarray(trajectory, dtype=float)[:, :2]
        distances = np.linalg.norm(positions[:, None, :] - obs[None, :, :], axis=2)
        return float(np.min(distances) - self.robot_radius - self.obstacle_radius)

    def evaluate_trajectory(self, trajectory, v, goal, obstacles,
                            cost_map=None, map_extents=None, resolution=0.05):
        """Lower cost is better; infinity means collision/infeasible."""
        trajectory = np.asarray(trajectory, dtype=float)
        goal = np.asarray(goal, dtype=float)
        if trajectory.ndim != 2 or trajectory.shape[1] < 3 or len(trajectory) == 0:
            return float("inf")
        if goal.size < 2 or not np.all(np.isfinite(trajectory)):
            return float("inf")
        if not np.all(np.isfinite(goal[:2])):
            return float("inf")
        if self._static_collision(trajectory, cost_map, map_extents, resolution):
            return float("inf")

        clearance = self._obstacle_clearance(trajectory, obstacles)
        if clearance <= self.safety_margin:
            return float("inf")

        start_dist = float(np.linalg.norm(goal[:2] - trajectory[0, :2]))
        end_dist = float(np.linalg.norm(goal[:2] - trajectory[-1, :2]))
        progress = start_dist - end_dist
        dx = goal[0] - trajectory[-1, 0]
        dz = goal[1] - trajectory[-1, 1]
        desired_heading = np.arctan2(dz, dx)
        heading_error = np.arctan2(np.sin(desired_heading - trajectory[-1, 2]),
                                   np.cos(desired_heading - trajectory[-1, 2]))

        safe_distance = 0.45
        if np.isinf(clearance) or clearance >= safe_distance:
            obstacle_cost = 0.0
        else:
            obstacle_cost = 1.0 / max(clearance, 1e-3)

        progress_cost = -self.progress_cost_gain * progress
        speed_cost = self.max_speed - float(v)
        total = (self.to_goal_cost_gain * abs(float(heading_error))
                 + self.dist_cost_gain * end_dist
                 + progress_cost
                 + self.obstacle_cost_gain * obstacle_cost
                 + self.speed_cost_gain * speed_cost)
        return float(total) if np.isfinite(total) else float("inf")

    @staticmethod
    def _samples(low, high, resolution, include_zero=False):
        """Sample an interval robustly, including both boundaries."""
        if low > high:
            return np.asarray([], dtype=float)
        values = np.arange(low, high + resolution * 0.5, resolution)
        additions = [low, high]
        if include_zero and low <= 0.0 <= high:
            additions.append(0.0)
        return np.unique(np.clip(np.append(values, additions), low, high))

    def plan(self, x_init, goal, obstacles, cost_map=None, map_extents=None,
             resolution=0.05):
        """Return the lowest-cost feasible [v, omega] and predicted trajectory."""
        state = np.asarray(x_init, dtype=float)
        goal = np.asarray(goal, dtype=float)
        if state.size < 5 or goal.size < 2:
            raise ValueError("x_init needs [x,z,heading,v,omega]; goal needs [x,z]")
        if not np.all(np.isfinite(state[:5])) or not np.all(np.isfinite(goal[:2])):
            self._last_warning = "Non-finite state or goal."
            return [0.0, 0.0], np.asarray([state[:3]], dtype=float)

        dw = self.calculate_dynamic_window(float(state[3]), float(state[4]))
        if dw[0] > dw[1] or dw[2] > dw[3]:
            self._last_warning = "Invalid dynamic window."
            return [0.0, 0.0], np.asarray([state[:3]], dtype=float)

        v_values = self._samples(dw[0], dw[1], self.v_resolution, include_zero=True)
        omega_values = self._samples(dw[2], dw[3], self.yaw_resolution, include_zero=True)
        best_u, best_trajectory = None, None
        min_cost = float("inf")
        rejected_static = rejected_dynamic = rejected_other = feasible_count = 0
        zero_cost = None
        moving_best_cost, moving_best_u = float("inf"), None

        for v in v_values:
            for omega in omega_values:
                trajectory = self.predict_trajectory(state, float(v), float(omega))
                if self._static_collision(trajectory, cost_map, map_extents, resolution):
                    rejected_static += 1
                    continue
                clearance = self._obstacle_clearance(trajectory, obstacles)
                if clearance <= self.safety_margin:
                    rejected_dynamic += 1
                    continue
                cost = self.evaluate_trajectory(
                    trajectory, float(v), goal, obstacles,
                    cost_map=cost_map, map_extents=map_extents, resolution=resolution
                )
                if not np.isfinite(cost):
                    rejected_other += 1
                    continue

                feasible_count += 1
                if abs(float(v)) < 1e-9 and abs(float(omega)) < 1e-9:
                    zero_cost = cost
                if float(v) > 1e-9 and cost < moving_best_cost:
                    moving_best_cost = cost
                    moving_best_u = [float(v), float(omega)]
                if cost < min_cost:
                    min_cost, best_u, best_trajectory = cost, [float(v), float(omega)], trajectory

        print("DWA diagnostic: "
              f"candidates={len(v_values) * len(omega_values)}, "
              f"feasible={feasible_count}, static_rejected={rejected_static}, "
              f"dynamic_rejected={rejected_dynamic}, other_rejected={rejected_other}, "
              f"zero_cost={zero_cost}, moving_best_cost={moving_best_cost}, "
              f"moving_best_u={moving_best_u}, best_cost={min_cost}, best_u={best_u}")

        if best_u is None:
            self._last_warning = "No feasible DWA trajectory."
            print("DWA STUCK: "
                  f"position=({state[0]:.3f}, {state[1]:.3f}), "
                  f"heading={state[2]:.3f}, v={state[3]:.3f}, omega={state[4]:.3f}, "
                  f"dynamic_window={dw}, "
                  f"cost_map_shape={None if cost_map is None else np.shape(cost_map)}, "
                  f"map_extents={map_extents}")
            return [0.0, 0.0], np.asarray([state[:3]], dtype=float)

        self._last_warning = None
        return best_u, best_trajectory
