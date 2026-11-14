"""test_map_3d.py

Builds a global 3D colored point cloud map from keyframes and camera poses.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.feature_extraction import detect_orb_features, match_features
from src.mapping import run_trajectory
from src.point_cloud import frame_to_point_cloud, transform_to_world
from src.utils import get_camera_matrix, load_associated_frames, load_rgbd_pair
import matplotlib.pyplot as plt
import numpy as np
from src.visual_odometry import estimate_relative_pose

DATASET_DIR = "data/freiburg1_xyz"
frames = load_associated_frames(DATASET_DIR)
K = get_camera_matrix()

# Use 100 frames for mapping
N = 100
frames_subset = frames[:N]

print(f"1. Estimating trajectory for {N} frames...")
trajectory, _, map_dp = run_trajectory(
    frames_subset,
    K,
    detect_fn=detect_orb_features,
    match_fn=match_features,
    pose_fn=estimate_relative_pose,
    frame_step=1,
    verbose=False,
)

print("2. Fusing point clouds into global 3D map...")
all_world_points = []
all_world_colors = []

# Map every 10th frame (keyframe subsampling to keep visualization fast)
keyframe_stride = 10

for i in range(0, len(trajectory), keyframe_stride):
    _, R, t = trajectory[i]
    _, rgb_path, _, depth_path = frames_subset[i]
    rgb, depth = load_rgbd_pair(rgb_path, depth_path)

    points_cam, colors = frame_to_point_cloud(
        rgb, depth, K, depth_scale=1.0, max_depth=3.0, step=8
    )
    points_world = transform_to_world(points_cam, R, t)

    all_world_points.append(points_world)
    all_world_colors.append(colors)

map_points = np.vstack(all_world_points)
map_colors = np.vstack(all_world_colors)

print(f"Total fused 3D map points: {len(map_points)}")

# Extract camera trajectory coordinates
traj_x = [t[0, 0] for _, _, t in trajectory]
traj_y = [t[1, 0] for _, _, t in trajectory]
traj_z = [t[2, 0] for _, _, t in trajectory]

# Plot 3D Map
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

# Subsample point cloud for smooth Matplotlib rendering
sub_idx = np.random.choice(
    len(map_points), size=min(15000, len(map_points)), replace=False
)
ax.scatter(
    map_points[sub_idx, 0],
    map_points[sub_idx, 2],
    -map_points[sub_idx, 1],
    c=map_colors[sub_idx],
    s=1,
    alpha=0.6,
)

# Plot camera trajectory line
ax.plot(traj_x, traj_z, -np.array(traj_y), "r-", linewidth=2.5, label="Camera Path")
ax.scatter([traj_x[0]], [traj_z[0]], [-traj_y[0]], c="blue", s=60, label="Start")

ax.set_xlabel("X (m)")
ax.set_ylabel("Z (m - Depth)")
ax.set_zlabel("Y (m - Height)")
ax.set_title("3D Visual SLAM Point Cloud Map & Camera Trajectory")
ax.legend()
plt.tight_layout()
plt.show()