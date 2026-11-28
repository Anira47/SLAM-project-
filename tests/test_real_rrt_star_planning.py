"""
tests/test_real_rrt_star_planning.py
Integrates the real TUM SLAM Map with the RRT* Global Path Planner.

RRT* is RANDOM: every run grows a different tree, so besides one drawn example this test
also repeats the planning many times and reports the success rate.

Usage (from the project root):
    python tests/test_real_rrt_star_planning.py                 # new random tree every run
    python tests/test_real_rrt_star_planning.py --seed 42       # repeatable result
    python tests/test_real_rrt_star_planning.py --runs 50       # success rate over 50 random trees
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import argparse
import contextlib
import io
import time

import numpy as np
import matplotlib.pyplot as plt

from src.utils import get_camera_matrix, load_associated_frames, load_rgbd_pair
from src.feature_extraction import detect_orb_features, match_features
from src.visual_odometry import estimate_relative_pose
from src.mapping import run_trajectory
from src.point_cloud import frame_to_point_cloud, transform_to_world
from src.map_representation import MapRepresentation
from src.astar_planner import AStarPlanner
from src.rrt_planner import segment_is_free, smooth_and_densify, path_length
from src.rrt_star_planner import RRTStarPlanner

RESOLUTION = 0.05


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


def nearest_free(cost_map, cell):
    """If `cell` lies inside an obstacle, return the closest free cell (so the test always runs)."""
    x, z = cell
    h, w = cost_map.shape
    if 0 <= x < w and 0 <= z < h and cost_map[z, x] == 0:
        return cell
    free = np.argwhere(cost_map == 0)                      # (z, x)
    k = int(np.argmin(np.hypot(free[:, 1] - x, free[:, 0] - z)))
    return (int(free[k][1]), int(free[k][0]))


def path_is_valid(cost_map, path, start, goal):
    pts = [np.asarray(p, dtype=float) for p in path]
    return (np.allclose(pts[0], start, atol=1e-6) and np.allclose(pts[-1], goal, atol=1e-6)
            and all(segment_is_free(cost_map, a, b, step=0.02, margin=0.0)
                    for a, b in zip(pts[:-1], pts[1:])))


def plan_once(cost_map, start, goal, seed):
    planner = RRTStarPlanner(cost_map, seed=seed)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        path = planner.plan(start, goal)
    return path, planner.last_stats, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None, help="fix the random tree (default: random)")
    ap.add_argument("--runs", type=int, default=20, help="how many random trees for the success rate")
    args = ap.parse_args()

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
    mapper = MapRepresentation(resolution=RESOLUTION, inflation_radius=0.20)
    obstacles = mapper.extract_ground_plane(real_3d_points, y_threshold=0.3)
    occupancy_grid, _ = mapper.generate_occupancy_grid(obstacles)
    cost_map = mapper.generate_cost_map(occupancy_grid)

    # Ensure start and goal are safely inside open space
    start = nearest_free(cost_map, (50, 1))
    goal = nearest_free(cost_map, (64, 38))
    print(f"   start={start}  goal={goal}")

    print("3. Planning Global Path with RRT*...")
    path, stats, secs = plan_once(cost_map, start, goal, args.seed)

    astar_path = AStarPlanner(cost_map).plan(start, goal)       # reference only

    smooth = None
    if path:
        smooth = smooth_and_densify(path, cost_map)
        print(f"RRT* path successfully generated with {len(path)} waypoints "
              f"({len(smooth)} after smoothing)!")
        print(f"   iterations={stats.get('iterations')}  tree nodes={stats.get('nodes')}  "
              f"time={secs * 1000:.0f} ms")
        print(f"   length: raw {path_length(path) * RESOLUTION:.2f} m | smoothed "
              f"{path_length(smooth) * RESOLUTION:.2f} m"
              + (f" | A* {path_length(astar_path) * RESOLUTION:.2f} m" if astar_path else ""))
        print(f"   collision check (strict, cell by cell): "
              f"{'PASSED' if path_is_valid(cost_map, smooth, start, goal) else 'FAILED'}")
    else:
        print("RRT* failed to find a path. Try another --seed or different start/goal coordinates.")

    # --- success rate over many random trees ---
    print(f"4. Repeating {args.runs} times with different random trees...")
    ok, lengths, times = 0, [], []
    for r in range(args.runs):
        p, st, s = plan_once(cost_map, start, goal, None if args.seed is None else args.seed + r)
        if p:
            sm = smooth_and_densify(p, cost_map)
            if path_is_valid(cost_map, sm, start, goal):
                ok += 1
                lengths.append(path_length(sm) * RESOLUTION)
                times.append(s * 1000)
    if ok:
        print(f"   success {ok}/{args.runs} | mean smoothed length {np.mean(lengths):.2f} m "
              f"(min {np.min(lengths):.2f}, max {np.max(lengths):.2f}) | mean time {np.mean(times):.0f} ms")
    else:
        print(f"   success 0/{args.runs}")

    # --- plot (same style as the A* test) ---
    plt.figure(figsize=(10, 8))
    plt.imshow(cost_map, cmap='Reds', origin='lower')
    if astar_path:
        plt.plot([p[0] for p in astar_path], [p[1] for p in astar_path], '--', color='gray',
                 linewidth=1.5, label='A* (reference)')
    if path:
        plt.plot([p[0] for p in path], [p[1] for p in path], color='lightblue', linewidth=1.5,
                 marker='.', markersize=4, label='RRT* raw tree path')
        plt.plot([p[0] for p in smooth], [p[1] for p in smooth], color='cyan', linewidth=2.5,
                 label='RRT* Global Path (smoothed)')

    plt.scatter(start[0], start[1], color='green', s=100, label='Start', zorder=5)
    plt.scatter(goal[0], goal[1], color='purple', s=100, label='Goal', zorder=5)
    plt.title(f"RRT* Navigation on Real SLAM Cost Map  (success {ok}/{args.runs})")
    plt.xlabel("X (Grid Cells)")
    plt.ylabel("Z (Grid Cells)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()