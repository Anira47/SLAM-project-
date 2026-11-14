"""
src/optimization.py
Lightweight Pose Graph Optimization (PGO) using SciPy Least Squares.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

def pose_to_vec(T):
    """Converts a 4x4 transformation matrix into a 6D vector [tx, ty, tz, rx, ry, rz]."""
    R = T[:3, :3]
    t = T[:3, 3]
    rvec, _ = cv2.Rodrigues(R)
    return np.hstack((t, rvec.flatten()))

def vec_to_pose(vec):
    """Converts a 6D vector into a 4x4 transformation matrix."""
    t = vec[:3]
    rvec = vec[3:]
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

class PoseGraphOptimizer:
    def __init__(self):
        # List of 4x4 poses indexed by keyframe ID
        self.poses = []
        # Constraints: (i, j, T_ij_measured, weight)
        self.edges = []

    def add_keyframe_pose(self, T_global):
        """Adds a new keyframe global pose and an odometry edge to the previous keyframe."""
        self.poses.append(np.copy(T_global))
        kf_idx = len(self.poses) - 1
        
        if kf_idx > 0:
            prev_pose = self.poses[kf_idx - 1]
            T_rel = np.linalg.inv(prev_pose) @ T_global
            self.edges.append({
                'from': kf_idx - 1,
                'to': kf_idx,
                'T_rel': T_rel,
                'weight': 1.0
            })
        return kf_idx

    def add_loop_closure_edge(self, kf_from_idx, kf_to_idx, T_relative_measured, weight=15.0):
        """Adds a heavily weighted loop closure constraint between matched keyframes."""
        self.edges.append({
            'from': kf_from_idx,
            'to': kf_to_idx,
            'T_rel': T_relative_measured,
            'weight': weight
        })

    def _residuals(self, params):
        """Calculates SE(3) pose error residuals for all graph edges."""
        num_poses = len(self.poses)
        current_poses = [vec_to_pose(params[i * 6:(i + 1) * 6]) for i in range(num_poses)]
        
        residuals = []
        for edge in self.edges:
            T_i = current_poses[edge['from']]
            T_j = current_poses[edge['to']]
            T_meas = edge['T_rel']
            weight = edge['weight']

            # Calculate error transformation
            T_est = np.linalg.inv(T_i) @ T_j
            T_err = np.linalg.inv(T_meas) @ T_est

            # Extract translation and rotation errors
            t_err = T_err[:3, 3]
            r_err, _ = cv2.Rodrigues(T_err[:3, :3])

            residuals.extend(weight * t_err)
            residuals.extend(weight * r_err.flatten())

        # Anchor the very first pose so the map doesn't float away
        anchor_error = params[:6] - pose_to_vec(self.poses[0])
        residuals.extend(100.0 * anchor_error)

        return np.array(residuals, dtype=np.float64)

    def optimize(self, max_iterations=50):
        """Executes Non-Linear Least Squares Optimization."""
        if len(self.poses) < 2 or not self.edges:
            return self.poses

        # Flatten all initial poses into a 1D array for SciPy
        x0 = np.concatenate([pose_to_vec(p) for p in self.poses])

        # Run Trust Region Reflective optimization
        res = least_squares(self._residuals, x0, method='trf', max_nfev=max_iterations, ftol=1e-4, xtol=1e-4)

        # Reconstruct updated 4x4 pose matrices
        optimized_poses = []
        for i in range(len(self.poses)):
            vec = res.x[i * 6:(i + 1) * 6]
            optimized_poses.append(vec_to_pose(vec))

        self.poses = optimized_poses
        return self.poses