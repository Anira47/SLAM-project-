"""
Run VO across the full sequence, plot the estimated trajectory,
and compare against ground truth.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from src.utils import load_associated_frames, get_camera_matrix
from src.feature_extraction import detect_orb_features, match_features
from src.visual_odometry import estimate_relative_pose
from src.mapping import run_trajectory

DATASET_DIR = "data/freiburg1_xyz"

frames = load_associated_frames(DATASET_DIR)
K = get_camera_matrix()

# Limit to first N frames for a quick first test (full sequence later)
N = 200
frames_subset = frames[:N]

print(f"Running VO on {len(frames_subset)} frames...")

trajectory, failed, map_db = run_trajectory(
    frames_subset, K,
    detect_fn=detect_orb_features,
    match_fn=match_features,
    pose_fn=estimate_relative_pose,
    frame_step=1
)

# Extract estimated x, z positions (top-down view; y is typically "up" in camera frame)
est_x = [t[0, 0] for _, _, t in trajectory]
est_z = [t[2, 0] for _, _, t in trajectory]

# Load ground truth for comparison
def load_groundtruth(filepath):
    timestamps, positions = [], []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if len(line) == 0 or line.startswith("#"):
                continue
            parts = line.split()
            timestamps.append(float(parts[0]))
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(timestamps), np.array(positions)

gt_timestamps, gt_positions = load_groundtruth(os.path.join(DATASET_DIR, "groundtruth.txt"))

# Find ground truth positions closest to our trajectory's timestamps
traj_timestamps = [t for t, _, _ in trajectory]
gt_x, gt_z = [], []
for t in traj_timestamps:
    closest_idx = np.argmin(np.abs(gt_timestamps - t))
    gt_x.append(gt_positions[closest_idx, 0])
    gt_z.append(gt_positions[closest_idx, 2])

# Align ground truth to start at the same origin as our estimate (TUM gt is in its own frame)
gt_x = np.array(gt_x) - gt_x[0]
gt_z = np.array(gt_z) - gt_z[0]

plt.figure(figsize=(8, 8))
plt.plot(est_x, est_z, 'b-', label='Estimated (VO)', linewidth=2)
plt.plot(gt_x, gt_z, 'g--', label='Ground Truth', linewidth=2)
plt.scatter([est_x[0]], [est_z[0]], c='black', marker='o', s=100, label='Start', zorder=5)
plt.xlabel('X (m)')
plt.ylabel('Z (m)')
plt.title(f'Estimated vs Ground Truth Trajectory (top-down, {N} frames)')
plt.legend()
plt.axis('equal')
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"\nFailed frames: {len(failed)} / {len(frames_subset)}")