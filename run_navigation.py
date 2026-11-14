import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(__file__))

from src.utils import (
    get_camera_matrix,
    load_associated_frames,
    load_rgbd_pair
)

from src.feature_extraction import (
    detect_orb_features,
    match_features
)

from src.visual_odometry import estimate_relative_pose
from src.mapping import run_trajectory
from src.point_cloud import frame_to_point_cloud, transform_to_world
from src.map_representation import MapRepresentation
from src.astar_planner import AStarPlanner


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = "data/freiburg1_xyz"

N_FRAMES = 150
KEYFRAME_STRIDE = 10

MAP_RESOLUTION = 0.05
INFLATION_RADIUS = 0.20

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 70)
print("             PHASE 2 — AUTONOMOUS NAVIGATION")
print("=" * 70)

print("\n[1/7] Loading RGB-D dataset...")

frames = load_associated_frames(DATASET_DIR)
K = get_camera_matrix()

frames_subset = frames[:N_FRAMES]

print(f"      Frames: {len(frames_subset)}")


# ============================================================
# 2. LOCALIZATION
# ============================================================

print("\n[2/7] Estimating robot/camera trajectory...")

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

print("\n[3/7] Building global 3D map...")

all_world_points = []

for i in range(0, len(trajectory), KEYFRAME_STRIDE):

    _, R, t = trajectory[i]

    _, rgb_path, _, depth_path = frames_subset[i]

    rgb, depth = load_rgbd_pair(
        rgb_path,
        depth_path
    )

    points_cam, _ = frame_to_point_cloud(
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


map_points = np.vstack(all_world_points)

print(f"      3D map points: {len(map_points)}")


# ============================================================
# 4. CREATE NAVIGATION MAP
# ============================================================

print("\n[4/7] Creating 2D navigation map...")

mapper = MapRepresentation(
    resolution=MAP_RESOLUTION,
    inflation_radius=INFLATION_RADIUS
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

print(f"      Grid size: {cost_map.shape}")
print(f"      Resolution: {MAP_RESOLUTION} m/cell")
print(f"      Inflation: {INFLATION_RADIUS} m")


# ============================================================
# 5. DETERMINE START POSITION
# ============================================================

print("\n[5/7] Setting robot start and goal...")

# Robot's initial estimated world position
_, start_R, start_t = trajectory[0]

robot_x = start_t[0, 0]
robot_z = start_t[2, 0]

min_x, max_x, min_z, max_z = extents

# Convert world coordinates -> grid coordinates
start_x = int(round(
    (robot_x - min_x) / MAP_RESOLUTION
))

start_z = int(round(
    (robot_z - min_z) / MAP_RESOLUTION
))

start = (start_x, start_z)


# ============================================================
# Find nearest free cell to start
# ============================================================

def nearest_free_cell(cost_map, start):
    """
    Find the closest free grid cell to a requested position.
    """

    height, width = cost_map.shape

    sx, sz = start

    candidates = []

    for z in range(height):
        for x in range(width):

            if cost_map[z, x] == 0:

                distance = (
                    (x - sx) ** 2 +
                    (z - sz) ** 2
                )

                candidates.append(
                    (distance, (x, z))
                )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0]
    )

    return candidates[0][1]


start = nearest_free_cell(
    cost_map,
    start
)

if start is None:
    raise RuntimeError(
        "No free starting position exists in the cost map."
    )


print(f"      Robot start: {start}")


# ============================================================
# SELECT A GOAL
# ============================================================

# For the first autonomous demo, choose a distant
# reachable-looking free location automatically.
# ============================================================
# SELECT A REACHABLE GOAL
# ============================================================

from scipy.ndimage import label

free_space = (cost_map == 0)

# Find connected free-space regions using 8-connectivity
structure = np.ones((3, 3), dtype=np.uint8)
labels, num_regions = label(
    free_space,
    structure=structure
)

sx, sz = start

# Check which connected region contains the robot
start_region = labels[sz, sx]

if start_region == 0:
    raise RuntimeError(
        "Robot start is not inside a connected free-space region."
    )

# Get all free cells belonging to the same region as start
reachable_cells = np.argwhere(
    labels == start_region
)

# Choose the farthest reachable cell
best_goal = None
best_distance = -1

for cell in reachable_cells:

    z = int(cell[0])
    x = int(cell[1])

    distance = (
        (x - sx) ** 2 +
        (z - sz) ** 2
    )

    if distance > best_distance:
        best_distance = distance
        best_goal = (x, z)

goal = best_goal

print(f"      Free-space regions: {num_regions}")
print(f"      Start region:       {start_region}")
print(f"      Reachable cells:    {len(reachable_cells)}")
print(f"      Navigation goal:    {goal}")

# ============================================================
# 6. RUN A*
# ============================================================

print("\n[6/7] Running A* global path planner...")

planner = AStarPlanner(
    cost_map
)

path = planner.plan(
    start,
    goal
)

if path is None:

    print("\n      ❌ A* could not find a path.")

    raise RuntimeError(
        "No collision-free path found."
    )


print(f"      ✅ Path found!")
print(f"      Path cells: {len(path)}")


# Calculate path length
path_length = 0.0

for i in range(1, len(path)):

    x1, z1 = path[i - 1]
    x2, z2 = path[i]

    distance = np.sqrt(
        (x2 - x1) ** 2 +
        (z2 - z1) ** 2
    )

    path_length += distance


path_length_m = (
    path_length * MAP_RESOLUTION
)

print(
    f"      Path length: "
    f"{path_length_m:.2f} m"
)


# ============================================================
# 7. VISUALIZE ROBOT + MAP + PATH
# ============================================================

print("\n[7/7] Generating navigation result...")

path_array = np.array(path)

plt.figure(figsize=(10, 8))

# Cost map
plt.imshow(
    cost_map,
    cmap="gray_r",
    origin="lower"
)

# A* path
plt.plot(
    path_array[:, 0],
    path_array[:, 1],
    linewidth=3,
    label="A* path"
)

# Start
plt.scatter(
    start[0],
    start[1],
    s=150,
    marker="o",
    label="Robot start",
    zorder=5
)

# Goal
plt.scatter(
    goal[0],
    goal[1],
    s=180,
    marker="*",
    label="Goal",
    zorder=5
)

plt.xlabel("X (grid)")
plt.ylabel("Z (grid)")

plt.title(
    "Autonomous Navigation — A* Path Planning"
)

plt.legend()

plt.grid(True, alpha=0.2)

plt.tight_layout()

output_file = os.path.join(
    OUTPUT_DIR,
    "navigation_path.png"
)

plt.savefig(
    output_file,
    dpi=150
)

plt.show()


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 70)
print("             PHASE 2 COMPLETE")
print("=" * 70)

print(f"Map size          : {cost_map.shape}")
print(f"Robot start       : {start}")
print(f"Goal              : {goal}")
print(f"A* path cells     : {len(path)}")
print(f"Path length       : {path_length_m:.2f} m")
print(f"Navigation result : {output_file}")

print("=" * 70)
