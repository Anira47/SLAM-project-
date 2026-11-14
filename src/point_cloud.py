"""point_cloud.py
Generates and transforms 3D point clouds from RGB-D frames and camera poses.
"""

import numpy as np


def frame_to_point_cloud(rgb, depth, K, depth_scale=5000.0, max_depth=4.0, step=4):
    """Back-project a single RGB-D frame into a 3D camera-frame point cloud.

    Args:
        rgb: (H, W, 3) image
        depth: (H, W) depth image in meters or raw units
        K: (3, 3) camera intrinsic matrix
        depth_scale: scaling factor if depth is raw uint16 (1.0 if already in
          meters)
        max_depth: filter out points farther than this distance (meters)
        step: pixel subsampling step (higher = faster, lower = denser)

    Returns:
        points_3d: (N, 3) array of 3D points in camera coordinates
        colors: (N, 3) array of normalized RGB colors [0, 1]
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Subsample pixels for efficiency
    v_indices = np.arange(0, depth.shape[0], step)
    u_indices = np.arange(0, depth.shape[1], step)
    u_grid, v_grid = np.meshgrid(u_indices, v_indices)

    # Sample depths and colors
    sampled_depth = depth[v_grid, u_grid]
    if sampled_depth.dtype == np.uint16 or depth_scale != 1.0:
        z = sampled_depth.astype(np.float32) / depth_scale
    else:
        z = sampled_depth.astype(np.float32)

    sampled_rgb = rgb[v_grid, u_grid]

    # Valid depth mask (filter out sensor noise and distant points)
    valid_mask = (z > 0.1) & (z < max_depth)

    z_valid = z[valid_mask]
    u_valid = u_grid[valid_mask]
    v_valid = v_grid[valid_mask]

    # Back-projection to 3D camera frame
    x_valid = (u_valid - cx) * z_valid / fx
    y_valid = (v_valid - cy) * z_valid / fy

    points_cam = np.vstack((x_valid, y_valid, z_valid)).T
    colors = sampled_rgb[valid_mask].astype(np.float32) / 255.0

    # Convert BGR to RGB for plotting if loaded via OpenCV
    if colors.shape[1] == 3:
        colors = colors[:, [2, 1, 0]]

    return points_cam, colors


def transform_to_world(points_cam, R, t):
    """Transform camera-frame 3D points into the global world frame using pose (R, t).

    World_point = R * Cam_point + t
    """
    if len(points_cam) == 0:
        return np.empty((0, 3))
    return (R @ points_cam.T).T + t.T