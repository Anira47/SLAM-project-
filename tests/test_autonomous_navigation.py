"""
tests/test_autonomous_navigation.py
Full System Integration: SLAM -> Mapping -> Global Planning -> DWA + Pure Pursuit.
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

from src.autonomous_navigator import AutonomousNavigator, AutonomousState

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

def get_safe_metric_target(target_metric, cost_map, navigator):
    min_x, max_x, min_z, max_z = navigator.map_extents
    # round(), not int(): must match AutonomousNavigator.metric_to_grid's
    # rounding exactly, or a "safe" cell found here can land on an occupied
    # cell after the caller re-converts it back to grid coordinates.
    grid_x = int(round((target_metric[0] - min_x) / navigator.resolution))
    grid_z = int(round((target_metric[1] - min_z) / navigator.resolution))

    grid_x = max(0, min(grid_x, cost_map.shape[1] - 1))
    grid_z = max(0, min(grid_z, cost_map.shape[0] - 1))

    if cost_map[grid_z, grid_x] == 0:
        return target_metric

    free_cells = np.argwhere(cost_map == 0)
    distances = np.hypot(free_cells[:, 0] - grid_z, free_cells[:, 1] - grid_x)
    best_z, best_x = free_cells[np.argmin(distances)]

    return [min_x + (best_x * navigator.resolution), min_z + (best_z * navigator.resolution)]

def main():
    print("=== VISUAL SLAM AUTONOMOUS NAVIGATION BOOT SEQUENCE ===")

    dwa_config = {
        'max_speed': 0.12,
        'min_speed': 0.0,
        'max_yawrate': 45.0,
        'max_accel': 0.4,
        'max_deltayawrate': 60.0,
        'v_resolution': 0.01,
        'yaw_resolution': 5.0,
        'dt': 0.1,
        # 2.0 s (was 4.0): at 0.12 m/s a 4 s arc is ~0.5 m long and clips the walls of this
        # narrow map at every bend, so DWA decides "standing still" is cheapest.
        'predict_time': 2.0,
        'to_goal_cost_gain': 1.5,
        'dist_cost_gain': 2.0,
        # 0.2 (was 3.0): the re-planned detour already keeps the required clearance from the
        # obstacle. A high 1/clearance repulsion here fights that detour and freezes the robot.
        # The hard collision check (clearance > safety_margin) is NOT affected by this gain.
        'obstacle_cost_gain': 0.2,
        'speed_cost_gain': 0.2,
        'robot_radius': 0.1,
        'obstacle_radius': 0.05,
        'safety_margin': 0.01,
        'progress_cost_gain': 5.0
    }

    pp_config = {
        'lookahead_distance': 0.2,
        'max_v': 0.1,
        'max_w': 0.8,
        'goal_tolerance': 0.1
    }

    navigator = AutonomousNavigator(resolution=0.05, dwa_config=dwa_config, pp_config=pp_config)

    print("\n[STATE: SLAM] Processing visual odometry...")
    DATASET_DIR = "data/freiburg1_xyz"
    frames = load_associated_frames(DATASET_DIR)[:50]
    K = get_camera_matrix()

    trajectory, _, _ = run_trajectory(frames, K, detect_orb_features, match_features, estimate_relative_pose, verbose=False)
    real_3d_points = build_3d_map(frames, K, trajectory)

    print("\n[STATE: MAPPING] Generating 2D Inflated Cost Map...")
    cost_map = navigator.build_map(real_3d_points, inflation_radius=0.20)

    print("\n[STATE: PLANNING] Computing shortest global route...")
    min_x, max_x, min_z, max_z = navigator.map_extents
    print(f"Map extents: X=[{min_x:.2f}, {max_x:.2f}]  Z=[{min_z:.2f}, {max_z:.2f}]")

    # The occupancy/cost map from a short trajectory with sparse point-cloud
    # coverage can end up split into several disconnected free-space regions.
    # Pick the largest free region and choose two far-apart points inside it
    # (approximate diameter via double farthest-point search).
    from scipy.ndimage import label
    free_mask = (cost_map == 0).astype(np.uint8)
    labeled, num_regions = label(free_mask, structure=np.ones((3, 3)))  # 8-connectivity
    print(f"Free-space regions found: {num_regions}")

    region_sizes = [(r, np.sum(labeled == r)) for r in range(1, num_regions + 1)]
    largest_region, largest_size = max(region_sizes, key=lambda rs: rs[1])
    print(f"Using largest region: id={largest_region}, size={largest_size} cells "
          f"(of {[s for _, s in region_sizes]} total)")

    region_cells = np.argwhere(labeled == largest_region)  # (N, 2) as (z, x)

    def farthest_from(pt_zx, cells):
        d = np.hypot(cells[:, 0] - pt_zx[0], cells[:, 1] - pt_zx[1])
        return cells[np.argmax(d)]

    seed = region_cells[0]
    point_a = farthest_from(seed, region_cells)
    point_b = farthest_from(point_a, region_cells)

    start_grid = (int(point_a[1]), int(point_a[0]))  # (x, z)
    goal_grid = (int(point_b[1]), int(point_b[0]))

    start_metric = [min_x + start_grid[0] * navigator.resolution, min_z + start_grid[1] * navigator.resolution]
    goal_metric = [min_x + goal_grid[0] * navigator.resolution, min_z + goal_grid[1] * navigator.resolution]
    print(f"Start grid={start_grid} metric={start_metric}")
    print(f"Goal grid={goal_grid} metric={goal_metric}")

    plt.figure(figsize=(8, 6))
    plt.imshow(labeled, cmap='tab20', origin='lower')
    plt.scatter([start_grid[0]], [start_grid[1]], c='cyan', s=100, label='Start')
    plt.scatter([goal_grid[0]], [goal_grid[1]], c='lime', s=100, marker='*', label='Goal')
    plt.title(f"Connected free-space regions ({num_regions} found) - using largest")
    plt.legend()
    plt.savefig("connectivity_debug.png", dpi=120)
    print("Saved connectivity_debug.png")

    global_path = navigator.plan_global_path(start_metric, goal_metric)
    if global_path is None:
        sys.exit(1)

    print(f"Global path generated with {len(global_path)} waypoints.")
    print("\n[STATE: NAVIGATING] Executing DWA + Pure Pursuit Tracking...")

    current_state = [start_metric[0], start_metric[1], 0.0, 0.0, 0.0]  # [x, z, theta, v, omega]
    trajectory_history = [[current_state[0], current_state[1]]]

    # Place the "unexpected" obstacle on the global path -- but at a spot where the robot can
    # physically drive around it. On this narrow map most of the path is a 20-35 cm wide
    # passage, and an obstacle dropped there seals it completely (no planner can fix that).
    obstacle_idx = navigator.find_bypassable_waypoint(global_path)
    if obstacle_idx is None:
        obstacle_idx = len(global_path) // 2
        print("WARNING: no bypassable spot on this path; the obstacle will block a narrow passage.")
    obstacle_wp = global_path[obstacle_idx]
    dynamic_obstacles = np.array([[obstacle_wp[0], obstacle_wp[1]]])
    print(f"Unexpected obstacle placed at waypoint {obstacle_idx}/{len(global_path)} "
          f"-> X={obstacle_wp[0]:.2f}, Z={obstacle_wp[1]:.2f}")

    reached = False
    for step in range(2500):
        v, omega = navigator.navigate_step(current_state, dynamic_obstacles)

        if navigator.state == AutonomousState.GOAL_REACHED:
            print(f"\nDESTINATION REACHED in {step} steps!")
            reached = True
            break

        theta = current_state[2]
        dt = dwa_config["dt"]

        # Update position (exact constant-turn-rate motion)
        if abs(omega) < 1e-8:
            current_state[0] += v * np.cos(theta) * dt
            current_state[1] += v * np.sin(theta) * dt
        else:
            current_state[0] += (v / omega) * (np.sin(theta + omega * dt) - np.sin(theta))
            current_state[1] += (v / omega) * (-np.cos(theta + omega * dt) + np.cos(theta))

        # Normalize heading to [-pi, pi]
        current_state[2] = np.arctan2(np.sin(theta + omega * dt), np.cos(theta + omega * dt))

        # Store current velocity and angular velocity
        current_state[3] = v
        current_state[4] = omega

        trajectory_history.append(current_state[:2].copy())

        if step % 100 == 0:
            print(f"Step {step}: X={current_state[0]:.2f}, Z={current_state[1]:.2f}, "
                  f"v={v:.3f}, omega={omega:.3f}")

    if not reached:
        print("Maximum steps reached; goal not confirmed.")

    history_arr = np.array(trajectory_history)
    global_arr = np.array(global_path)

    min_x, max_x, min_z, max_z = navigator.map_extents
    plt.figure(figsize=(10, 8))
    plt.imshow(cost_map, cmap='Reds', origin='lower', extent=[min_x, max_x, min_z, max_z])

    plt.plot(global_arr[:, 0], global_arr[:, 1], '--k', linewidth=2, label='A* Global Path (Planned)')
    if navigator.replan_count > 0:
        detour = np.array(navigator.global_path_metric)
        plt.plot(detour[:, 0], detour[:, 1], ':', color='orange', linewidth=3,
                 label=f'Re-planned Detour ({navigator.replan_count}x)')
    plt.plot(history_arr[:, 0], history_arr[:, 1], '-b', linewidth=3, label='Robot Executed Path (DWA)')
    plt.scatter(dynamic_obstacles[:, 0], dynamic_obstacles[:, 1], color='red', s=150, label='Unexpected Obstacle')
    plt.gca().add_patch(plt.Circle(dynamic_obstacles[0], navigator._required_clearance(),
                                   fill=False, color='red', linestyle=':', linewidth=1.5))
    plt.scatter(start_metric[0], start_metric[1], color='cyan', s=100, label='Start')
    plt.scatter(goal_metric[0], goal_metric[1], color='green', s=200, marker='*', label='Goal')

    plt.title("Module 6: Full Autonomous Navigation Integration")
    plt.xlabel("X (meters)")
    plt.ylabel("Z (meters)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    main()