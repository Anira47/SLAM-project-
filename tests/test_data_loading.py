"""
Quick sanity check: load the first associated RGB-D frame pair and display them.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))  # allow importing from src/

import matplotlib.pyplot as plt
from src.utils import load_associated_frames, load_rgbd_pair

DATASET_DIR = "data/freiburg1_xyz"

matches = load_associated_frames(DATASET_DIR)
print(f"Total associated frame pairs: {len(matches)}")

# Load the first pair
rgb_t, rgb_path, depth_t, depth_path = matches[0]
print(f"First pair -> RGB t={rgb_t}, path={rgb_path}")
print(f"             Depth t={depth_t}, path={depth_path}")

rgb, depth = load_rgbd_pair(rgb_path, depth_path)
print(f"RGB shape: {rgb.shape}, dtype: {rgb.dtype}")
print(f"Depth shape: {depth.shape}, dtype: {depth.dtype}, min={depth.min():.3f}m, max={depth.max():.3f}m")

# Visualize side by side
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(rgb[:, :, ::-1])  # BGR -> RGB for correct color display
axes[0].set_title("RGB")
axes[0].axis("off")

axes[1].imshow(depth, cmap="viridis")
axes[1].set_title("Depth (meters)")
axes[1].axis("off")

plt.tight_layout()
plt.show()