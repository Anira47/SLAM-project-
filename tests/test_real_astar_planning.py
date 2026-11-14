"""
tests/test_real_astar_planning.py
Integrates the real TUM SLAM Map with the A* Global Path Planner.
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
from src.astar_planner import AStarPlanner

def build_3d_map(frames_subset, K, trajectory):
    all_world_points = []
    for i in range(0, len(trajectory), 10):
        _, R, t = trajectory[i]
        _, rgb_path, _, depth_path = frames_subset[i]
        rgb, depth = load_rgbd_pair(rgb_path, depth_path)
        points_cam, _ = frame_to_point_cloud(rgb, depth, K, depth_scale=1.0, max_depth=3.0, step=8)
        points_world = transform_to_world(points_cam, R, t)
        all_world_points.append(points_world)
    return np.vstack(all_world_points)

def main():
    DATASET_DIR = "data/freiburg1_xyz"

    print("1. Loading Dataset and Running SLAM pipeline...")

    frames = load_associated_frames(DATASET_DIR)
    K = get_camera_matrix()
    frames_subset = frames[:150]
    
    trajectory, _, _ = run_trajectory(
        frames_subset, K, detect_orb_features, match_features, estimate_relative_pose, frame_step=1, verbose=False
    )
    real_3d_points = build_3d_map(frames_subset, K, trajectory)
    print("2. Generating 2D Inflated Cost Map...")
    
    mapper = MapRepresentation(resolution=0.05, inflation_radius=0.20)
    obstacles = mapper.extract_ground_plane(real_3d_points, y_threshold=0.3)
    occupancy_grid, _ = mapper.generate_occupancy_grid(obstacles)
    cost_map = mapper.generate_cost_map(occupancy_grid)

    print("3. Planning Global Path with A*...")

    planner = AStarPlanner(cost_map)
    start = (50, 1)  
    goal = (64, 38)   
    path = planner.plan(start, goal)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(cost_map, cmap='Reds', origin='lower')
    if path:
        path_x = [p[0] for p in path]
        path_z = [p[1] for p in path]
        plt.plot(path_x, path_z, color='blue', linewidth=2, label='A* Global Path')
        print(f"Path successfully generated with {len(path)} waypoints!")
  
    plt.scatter(start[0], start[1], color='green', s=100, label='Start', zorder=5)
    plt.scatter(goal[0], goal[1], color='purple', s=100, label='Goal', zorder=5)
    plt.title("A* Navigation on Real SLAM Cost Map")
    plt.xlabel("X (Grid Cells)")
    plt.ylabel("Z (Grid Cells)")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()