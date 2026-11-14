"""
Quick sanity check: detect and match ORB features between two consecutive frames.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import cv2
import matplotlib.pyplot as plt
from src.utils import load_associated_frames, load_rgbd_pair
from src.feature_extraction import detect_orb_features, match_features

DATASET_DIR = "data/freiburg1_xyz"

matches_list = load_associated_frames(DATASET_DIR)

# Take two nearby frames (not adjacent, skip a few for visible motion)
frame_idx_1 = 0
frame_idx_2 = 5

_, rgb_path_1, _, depth_path_1 = matches_list[frame_idx_1]
_, rgb_path_2, _, depth_path_2 = matches_list[frame_idx_2]

rgb1, depth1 = load_rgbd_pair(rgb_path_1, depth_path_1)
rgb2, depth2 = load_rgbd_pair(rgb_path_2, depth_path_2)

kp1, des1 = detect_orb_features(rgb1)
kp2, des2 = detect_orb_features(rgb2)

print(f"Frame 1: {len(kp1)} keypoints")
print(f"Frame 2: {len(kp2)} keypoints")

good_matches = match_features(des1, des2)
print(f"Good matches after ratio test: {len(good_matches)}")

# Visualize matches
img_matches = cv2.drawMatches(
    rgb1, kp1, rgb2, kp2, good_matches, None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

plt.figure(figsize=(14, 6))
plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
plt.title(f"ORB Feature Matches: {len(good_matches)} good matches")
plt.axis("off")
plt.tight_layout()
plt.show()