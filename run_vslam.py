import os
import numpy as np
import matplotlib.pyplot as plt

from src.utils import load_associated_frames, get_camera_matrix
from src.feature_extraction import detect_orb_features, match_features
from src.visual_odometry import estimate_relative_pose
from src.mapping import run_trajectory


DATASET_DIR = "data/freiburg1_xyz"
N = 200


def load_groundtruth(filepath):
    timestamps = []
    positions = []

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()
            timestamps.append(float(parts[0]))
            positions.append([
                float(parts[1]),
                float(parts[2]),
                float(parts[3])
            ])

    return np.array(timestamps), np.array(positions)


def main():
    print("=" * 65)
    print("              RGB-D VISUAL SLAM DEMONSTRATION")
    print("=" * 65)

    # ---------------------------------------------------------
    # 1. Dataset
    # ---------------------------------------------------------
    print("\n[1/5] Loading TUM RGB-D dataset...")

    frames = load_associated_frames(DATASET_DIR)
    K = get_camera_matrix()

    frames = frames[:N]

    print(f"      Dataset: {DATASET_DIR}")
    print(f"      Frames selected: {len(frames)}")
    print("      Camera intrinsics loaded.")

    # ---------------------------------------------------------
    # 2. Feature extraction
    # ---------------------------------------------------------
    print("\n[2/5] Initializing visual front-end...")
    print("      Feature detector: ORB")
    print("      Descriptor matcher: BFMatcher + Hamming")
    print("      Pose estimation: PnP + RANSAC")

    # ---------------------------------------------------------
    # 3. Visual odometry + mapping
    # ---------------------------------------------------------
    print("\n[3/5] Running RGB-D visual odometry...")
    print("      Building global camera trajectory...")
    print("      Creating keyframes...")
    print()

    trajectory, failed, map_db = run_trajectory(
        frames,
        K,
        detect_fn=detect_orb_features,
        match_fn=match_features,
        pose_fn=estimate_relative_pose,
        frame_step=1,
        verbose=True
    )

    # ---------------------------------------------------------
    # 4. Statistics
    # ---------------------------------------------------------
    print("\n[4/5] Processing results...")

    successful = len(trajectory) - len(failed)

    print(f"      Total frames processed : {len(frames)}")
    print(f"      Successful poses       : {successful}")
    print(f"      Failed frames          : {len(failed)}")
    print(f"      Keyframes stored       : {len(map_db.keyframes)}")

    if len(trajectory) < 2:
        print("\nERROR: Not enough trajectory points.")
        return

    # Estimated trajectory
    est_positions = np.array([
        t.flatten()
        for _, _, t in trajectory
    ])

    est_x = est_positions[:, 0]
    est_z = est_positions[:, 2]

    # ---------------------------------------------------------
    # 5. Ground truth comparison
    # ---------------------------------------------------------
    print("\n[5/5] Comparing estimated trajectory with ground truth...")

    gt_timestamps, gt_positions = load_groundtruth(
        os.path.join(DATASET_DIR, "groundtruth.txt")
    )

    traj_timestamps = np.array([
        timestamp
        for timestamp, _, _ in trajectory
    ])

    gt_x = []
    gt_z = []

    for timestamp in traj_timestamps:
        closest_idx = np.argmin(
            np.abs(gt_timestamps - timestamp)
        )

        gt_x.append(gt_positions[closest_idx, 0])
        gt_z.append(gt_positions[closest_idx, 2])

    gt_x = np.array(gt_x)
    gt_z = np.array(gt_z)

    # Align both trajectories to the same starting position
    est_x = est_x - est_x[0]
    est_z = est_z - est_z[0]

    gt_x = gt_x - gt_x[0]
    gt_z = gt_z - gt_z[0]

    # ---------------------------------------------------------
    # Final statistics
    # ---------------------------------------------------------
    estimated_distance = np.sum(
        np.sqrt(
            np.diff(est_x) ** 2 +
            np.diff(est_z) ** 2
        )
    )

    ground_truth_distance = np.sum(
        np.sqrt(
            np.diff(gt_x) ** 2 +
            np.diff(gt_z) ** 2
        )
    )

    print("\n" + "=" * 65)
    print("                    VSLAM RESULTS")
    print("=" * 65)

    print(f"Frames processed       : {len(frames)}")
    print(f"Successful poses       : {successful}")
    print(f"Failed frames          : {len(failed)}")
    print(f"Keyframes              : {len(map_db.keyframes)}")
    print(f"Estimated path length  : {estimated_distance:.3f} m")
    print(f"Ground truth path      : {ground_truth_distance:.3f} m")

    if ground_truth_distance > 0:
        path_ratio = estimated_distance / ground_truth_distance
        print(f"Path length ratio      : {path_ratio:.3f}")

    print("=" * 65)

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------
    plt.figure(figsize=(9, 9))

    plt.plot(
        est_x,
        est_z,
        label="Estimated trajectory",
        linewidth=2
    )

    plt.plot(
        gt_x,
        gt_z,
        "--",
        label="Ground truth",
        linewidth=2
    )

    plt.scatter(
        est_x[0],
        est_z[0],
        marker="o",
        s=100,
        label="Start",
        zorder=5
    )

    plt.xlabel("X (m)")
    plt.ylabel("Z (m)")
    plt.title("RGB-D Visual SLAM — Estimated vs Ground Truth")
    plt.legend()
    plt.axis("equal")
    plt.grid(True)
    plt.tight_layout()

    output_file = "vslam_trajectory.png"
    plt.savefig(output_file, dpi=200)

    print(f"\nTrajectory plot saved to: {output_file}")
    print("\nVSLAM front-end demonstration complete.")

    plt.show()


if __name__ == "__main__":
    main()
