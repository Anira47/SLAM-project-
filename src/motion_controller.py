"""
src/motion_controller.py
Pure Pursuit Motion Controller for Differential Drive Robots.
"""

import numpy as np

class PurePursuitController:
    def __init__(self, config):
        self.lookahead_distance = config.get('lookahead_distance', 0.5) # meters
        self.max_v = config.get('max_v', 0.8)                           # m/s
        self.max_w = config.get('max_w', 1.5)                           # rad/s
        self.goal_tolerance = config.get('goal_tolerance', 0.2)         # meters

    def _get_lookahead_point(self, pose, path):
        """Finds the point on the path that is lookahead_distance away."""
        robot_x, robot_y = pose[0], pose[1]
        
        # Find the closest point on the path first to avoid searching backward
        distances = [np.hypot(robot_x - p[0], robot_y - p[1]) for p in path]
        closest_idx = np.argmin(distances)
        
        # Search forward from the closest point to find the lookahead target
        for i in range(closest_idx, len(path)):
            dist = np.hypot(robot_x - path[i][0], robot_y - path[i][1])
            if dist >= self.lookahead_distance:
                return path[i]
                
        # If the end of the path is closer than the lookahead distance, aim for the final goal
        return path[-1]

    def compute_velocity(self, current_pose, path):
        """
        Calculates linear (v) and angular (omega) velocities to track the path.
        current_pose: [x, y, theta]
        path: List of [x, y] waypoints
        """
        robot_x, robot_y, robot_theta = current_pose
        goal = path[-1]
        
        # Check if we have reached the goal
        dist_to_goal = np.hypot(robot_x - goal[0], robot_y - goal[1])
        if dist_to_goal < self.goal_tolerance:
            return 0.0, 0.0, True # v, omega, goal_reached

        # 1. Find the target lookahead point
        target_point = self._get_lookahead_point(current_pose, path)
        
        # 2. Calculate the angle between the robot's heading and the target point
        target_angle = np.arctan2(target_point[1] - robot_y, target_point[0] - robot_x)
        alpha = target_angle - robot_theta
        
        # Normalize the angle alpha to strictly fall between [-pi, pi]
        alpha = np.arctan2(np.sin(alpha), np.cos(alpha))
        
        # 3. Calculate Curvature and Angular Velocity
        # Pure Pursuit geometric formula: curvature = (2 * sin(alpha)) / lookahead_distance
        curvature = (2.0 * np.sin(alpha)) / self.lookahead_distance
        
        # Set a constant forward velocity (could be dynamically adjusted using PID later)
        v = self.max_v
        
        # Calculate angular velocity (omega = v * curvature)
        omega = v * curvature
        
        # Clamp angular velocity to hardware limits
        omega = np.clip(omega, -self.max_w, self.max_w)
        
        # Slow down smoothly as we approach the final goal
        if dist_to_goal < self.lookahead_distance:
            v = self.max_v * (dist_to_goal / self.lookahead_distance)
            v = max(v, 0.1) # Don't stall completely before reaching the threshold

        return v, omega, False