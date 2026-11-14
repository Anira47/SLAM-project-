import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(__file__))

from src.utils import get_camera_matrix, load_associated_frames, load_rgbd_pair
from src.feature_extraction import detect_orb_features, match_features
from src.visual_odometry import estimate_relative_pose
from src.mapping import run_trajectory
from src.point_cloud import frame_to_point_cloud, transform_to_world
from src.map_representation import MapRepresentation


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = "data/freiburg1_xyz"
N_FRAMES = 150
KEYFRAME_STRIDE = 10

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. LOAD RGB-D DATA
# ============================================================

print("=" * 65)
print("              PHASE 1 — RGB-D VISUAL SLAM")
print("=" * 65)

print("\n[1/6] Loading RGB-D dataset...")

frames = load_associated_frames(DATASET_DIR)
K = get_camera_matrix()

frames_subset = frames[:N_FRAMES]

print(f"      Dataset: {DATASET_DIR}")
print(f"      Frames:  {len(frames_subset)}")


# ============================================================
# 2. VISUAL LOCALIZATION
# ============================================================

print("\n[2/6] Running visual localization...")
print("      ORB + feature matching + PnP/RANSAC")

trajectory, failed_frames, map_db = run_trajectory(
    frames_subset,
    K,
    detect_fn=detect_orb_features,
    match_fn=match_features,
    pose_fn=estimate_relative_pose,
    frame_step=1,
    verbose=False
)

print(f"      Successful poses: {len(trajectory) - len(failed_frames)}")
print(f"      Failed frames:    {len(failed_frames)}")
print(f"      Keyframes:        {len(map_db.keyframes)}")


# ============================================================
# 3. BUILD GLOBAL 3D MAP
# ============================================================

print("\n[3/6] Building global 3D map...")

all_world_points = []
all_world_colors = []

for i in range(0, len(trajectory), KEYFRAME_STRIDE):

    _, R, t = trajectory[i]

    _, rgb_path, _, depth_path = frames_subset[i]

    rgb, depth = load_rgbd_pair(rgb_path, depth_path)

    points_cam, colors = frame_to_point_cloud(
        rgb,
        depth,
        K,
        depth_scale=1.0,
        max_depth=3.0,
        step=8
    )

    points_world = transform_to_world(
        points_cam,
        R,
        t
    )

    all_world_points.append(points_world)
    all_world_colors.append(colors)


map_points = np.vstack(all_world_points)
map_colors = np.vstack(all_world_colors)

print(f"      Global 3D points: {len(map_points)}")


# ============================================================
# 4. CREATE 2D OCCUPANCY MAP
# ============================================================

print("\n[4/6] Creating 2D occupancy map...")

mapper = MapRepresentation(
    resolution=0.05,
    inflation_radius=0.20
)

obstacles = mapper.extract_ground_plane(
    map_points,
    y_threshold=0.30
)

occupancy_grid, extents = mapper.generate_occupancy_grid(
    obstacles
)

cost_map = mapper.generate_cost_map(
    occupancy_grid
)

print(f"      Grid size: {occupancy_grid.shape}")


# ============================================================
# 5. SAVE TRAJECTORY
# ============================================================

print("\n[5/6] Saving localization result...")

traj_x = np.array([t[0, 0] for _, _, t in trajectory])
traj_z = np.array([t[2, 0] for _, _, t in trajectory])

plt.figure(figsize=(8, 8))

plt.plot(
    traj_x,
    traj_z,
    linewidth=2,
    label="Camera trajectory"
)

plt.scatter(
    traj_x[0],
    traj_z[0],
    s=80,
    label="Start"
)

plt.xlabel("X (m)")
plt.ylabel("Z (m)")
plt.title("RGB-D Visual Localization")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()

trajectory_file = os.path.join(
    OUTPUT_DIR,
    "trajectory.png"
)

plt.savefig(trajectory_file, dpi=150)
plt.close()


# ============================================================
# 6. SAVE MAPS
# ============================================================

print("\n[6/6] Saving navigation maps...")

# 2D occupancy grid

plt.figure(figsize=(8, 6))

plt.imshow(
    occupancy_grid,
    cmap="binary",
    origin="lower"
)

plt.title("2D Occupancy Grid")
plt.xlabel("X grid")
plt.ylabel("Z grid")
plt.tight_layout()

occupancy_file = os.path.join(
    OUTPUT_DIR,
    "occupancy_grid.png"
)

plt.savefig(occupancy_file, dpi=150)
plt.close()


# Cost map

plt.figure(figsize=(8, 6))

plt.imshow(
    cost_map,
    cmap="Reds",
    origin="lower"
)

plt.title("Inflated Cost Map")
plt.xlabel("X grid")
plt.ylabel("Z grid")
plt.tight_layout()

cost_file = os.path.join(
    OUTPUT_DIR,
    "cost_map.png"
)

plt.savefig(cost_file, dpi=150)
plt.close()


# 3D point cloud

sample_size = min(
    15000,
    len(map_points)
)

sample_indices = np.random.choice(
    len(map_points),
    sample_size,
    replace=False
)

fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(
    111,
    projection="3d"
)

ax.scatter(
    map_points[sample_indices, 0],
    map_points[sample_indices, 2],
    -map_points[sample_indices, 1],
    c=map_colors[sample_indices],
    s=1,
    alpha=0.6
)

ax.plot(
    traj_x,
    traj_z,
    -np.array([t[1, 0] for _, _, t in trajectory]),
    linewidth=2,
    label="Camera trajectory"
)

ax.set_xlabel("X (m)")
ax.set_ylabel("Z (m)")
ax.set_zlabel("Y (m)")
ax.set_title("Global 3D RGB-D Map")
ax.legend()

plt.tight_layout()

map3d_file = os.path.join(
    OUTPUT_DIR,
    "map_3d.png"
)

plt.savefig(map3d_file, dpi=150)
plt.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("                  PHASE 1 COMPLETE")
print("=" * 65)

print(f"Frames processed : {len(frames_subset)}")
print(f"Successful poses : {len(trajectory) - len(failed_frames)}")
print(f"Failed frames    : {len(failed_frames)}")
print(f"Keyframes        : {len(map_db.keyframes)}")
print(f"3D map points    : {len(map_points)}")

print("\nGenerated files:")

print(f"  {trajectory_file}")
print(f"  {map3d_file}")
print(f"  {occupancy_file}")
print(f"  {cost_file}")

print("=" * 65)