"""
Test frame-to-frame pose estimation using PnP + RANSAC.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from src.utils import load_associated_frames, load_rgbd_pair, get_camera_matrix
from src.feature_extraction import detect_orb_features, match_features
from src.visual_odometry import estimate_relative_pose

DATASET_DIR = "data/freiburg1_xyz"

frames = load_associated_frames(DATASET_DIR)
K = get_camera_matrix()

frame_idx_1 = 0
frame_idx_2 = 5

_, rgb_path_1, _, depth_path_1 = frames[frame_idx_1]
_, rgb_path_2, _, depth_path_2 = frames[frame_idx_2]

rgb1, depth1 = load_rgbd_pair(rgb_path_1, depth_path_1)
rgb2, depth2 = load_rgbd_pair(rgb_path_2, depth_path_2)

kp1, des1 = detect_orb_features(rgb1)
kp2, des2 = detect_orb_features(rgb2)
good_matches = match_features(des1, des2)

print(f"Good matches before PnP: {len(good_matches)}")

R, t, inlier_matches, num_valid_3d = estimate_relative_pose(kp1, kp2, good_matches, depth1, K)

print(f"Matches with valid depth (usable for PnP): {num_valid_3d}")

if R is not None:
    print(f"Inlier matches after RANSAC: {len(inlier_matches)}")
    print("\nRotation matrix R:")
    print(R)
    print("\nTranslation vector t (meters):")
    print(t.flatten())

    euler_angles = Rotation.from_matrix(R).as_euler('xyz', degrees=True)
    print(f"\nRotation as Euler angles (deg): {euler_angles}")
    print(f"Translation magnitude: {np.linalg.norm(t):.4f} m")

    # Visualize inlier matches
    img_matches = cv2.drawMatches(
        rgb1, kp1, rgb2, kp2, inlier_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    import matplotlib.pyplot as plt
    plt.figure(figsize=(14, 6))
    plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
    plt.title(f"PnP RANSAC Inliers: {len(inlier_matches)} matches")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
else:
    print("Pose estimation failed.")