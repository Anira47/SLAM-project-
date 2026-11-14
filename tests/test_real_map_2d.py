"""
tests/test_real_map_2d.py
Runs the VSLAM pipeline to generate a real 3D point cloud, 
then converts it into a 2D Occupancy Grid and Cost Map.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from src.utils import get_camera_matrix, load_associated_frames, load_rgbd_pair
from src.feature_extraction import detect_orb_features, match_features
from src.visual_odometry import estimate_relative_pose
from src.mapping import run_trajectory
from src.point_cloud import frame_to_point_cloud, transform_to_world
from src.map_representation import MapRepresentation

def build_3d_map(frames_subset, K, trajectory):
    """Reconstructs the global 3D point cloud from KeyFrames."""
    all_world_points = []
    
    # Process every 10th frame to keep mapping fast and lightweight
    keyframe_stride = 10
    for i in range(0, len(trajectory), keyframe_stride):
        _, R, t = trajectory[i]
        _, rgb_path, _, depth_path = frames_subset[i]
        rgb, depth = load_rgbd_pair(rgb_path, depth_path)

        # Back-project to 3D and transform to global coordinates
        points_cam, _ = frame_to_point_cloud(rgb, depth, K, depth_scale=1.0, max_depth=3.0, step=8)
        points_world = transform_to_world(points_cam, R, t)
        all_world_points.append(points_world)

    return np.vstack(all_world_points)

def main():
    DATASET_DIR = "data/freiburg1_xyz"
    frames = load_associated_frames(DATASET_DIR)
    K = get_camera_matrix()

    # Use 150 frames to get a good chunk of the room
    N = 150
    frames_subset = frames[:N]

    print(f"1. Running SLAM tracking for {N} frames...")
    trajectory, _, _ = run_trajectory(
        frames_subset, K,
        detect_fn=detect_orb_features,
        match_fn=match_features,
        pose_fn=estimate_relative_pose,
        frame_step=1,
        verbose=False
    )

    print("2. Generating Real 3D Point Cloud...")
    real_3d_points = build_3d_map(frames_subset, K, trajectory)
    print(f"   -> Map generated with {len(real_3d_points)} points.")

    print("3. Converting 3D Map to 2D Representation...")
    # Initialize mapper (5cm resolution, 20cm inflation radius)
    mapper = MapRepresentation(resolution=0.05, inflation_radius=0.20)
    
    # Extract ground (y_threshold might need tuning based on how TUM's camera is tilted)
    obstacles = mapper.extract_ground_plane(real_3d_points, y_threshold=0.3)
    
    # Generate 2D Grids
    occupancy_grid, extents = mapper.generate_occupancy_grid(obstacles)
    cost_map = mapper.generate_cost_map(occupancy_grid)

    print("4. Plotting Results...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(occupancy_grid, cmap='binary', origin='lower')
    axes[0].set_title("Real SLAM 2D Occupancy Grid")
    
    axes[1].imshow(cost_map, cmap='Reds', origin='lower')
    axes[1].set_title("Real SLAM Inflated Cost Map")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()