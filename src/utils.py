"""
utils.py
Utilities for loading and associating TUM RGB-D dataset frames.
"""

import os
import cv2
import numpy as np


# TUM freiburg1 camera intrinsics (fixed, published by TUM for this specific sequence/camera).
# These come from the TUM dataset's camera calibration page for the Freiburg 1 sequences.
FR1_INTRINSICS = {
    "fx": 517.3,
    "fy": 516.5,
    "cx": 318.6,
    "cy": 255.3,
    "depth_scale": 5000.0,  # TUM depth images: pixel value / 5000.0 = depth in meters
}


def get_camera_matrix(intrinsics=FR1_INTRINSICS):
    """Build a 3x3 camera intrinsic matrix K from a dict of fx, fy, cx, cy."""
    K = np.array([
        [intrinsics["fx"], 0, intrinsics["cx"]],
        [0, intrinsics["fy"], intrinsics["cy"]],
        [0, 0, 1]
    ], dtype=np.float64)
    return K


def read_file_list(filepath):
    """
    Read a TUM-format file (rgb.txt or depth.txt).
    Each non-comment line looks like: <timestamp> <relative_path>

    Returns:
        dict: {timestamp (float): relative_path (str)}
    """
    file_dict = {}
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if len(line) == 0 or line.startswith("#"):
                continue  # skip empty lines and comments
            parts = line.split()
            timestamp = float(parts[0])
            path = parts[1]
            file_dict[timestamp] = path
    return file_dict


def associate(rgb_dict, depth_dict, max_difference=0.02):
    """
    Associate RGB and depth frames by closest timestamp.
    TUM's RGB and depth streams are not perfectly synchronized, so we match
    each RGB timestamp to the closest depth timestamp within max_difference seconds.

    Args:
        rgb_dict: {timestamp: path} from read_file_list on rgb.txt
        depth_dict: {timestamp: path} from read_file_list on depth.txt
        max_difference: max allowed time gap (seconds) to consider a valid match

    Returns:
        list of tuples: [(rgb_timestamp, rgb_path, depth_timestamp, depth_path), ...]
        sorted by rgb_timestamp.
    """
    rgb_times = sorted(rgb_dict.keys())
    depth_times = sorted(depth_dict.keys())

    matches = []
    depth_idx = 0

    for rgb_t in rgb_times:
        # Find the closest depth timestamp (simple linear scan is fine, ~15k lines max)
        best_depth_t = None
        best_diff = float("inf")
        for depth_t in depth_times:
            diff = abs(rgb_t - depth_t)
            if diff < best_diff:
                best_diff = diff
                best_depth_t = depth_t

        if best_diff <= max_difference:
            matches.append((rgb_t, rgb_dict[rgb_t], best_depth_t, depth_dict[best_depth_t]))

    return matches


def load_associated_frames(dataset_dir, max_difference=0.02):
    """
    Load and associate all RGB-D frame pairs for a TUM dataset sequence folder.

    Args:
        dataset_dir: path to e.g. data/freiburg1_xyz/

    Returns:
        list of tuples: [(rgb_timestamp, rgb_full_path, depth_timestamp, depth_full_path), ...]
    """
    rgb_dict = read_file_list(os.path.join(dataset_dir, "rgb.txt"))
    depth_dict = read_file_list(os.path.join(dataset_dir, "depth.txt"))

    matches = associate(rgb_dict, depth_dict, max_difference)

    # Convert relative paths to full paths
    full_matches = []
    for rgb_t, rgb_path, depth_t, depth_path in matches:
        full_rgb = os.path.join(dataset_dir, rgb_path)
        full_depth = os.path.join(dataset_dir, depth_path)
        full_matches.append((rgb_t, full_rgb, depth_t, full_depth))

    return full_matches


def load_rgbd_pair(rgb_path, depth_path):
    """
    Load one RGB image and its corresponding depth image.

    Returns:
        rgb: HxWx3 BGR image (uint8), as loaded by OpenCV
        depth: HxW depth image in meters (float32)
    """
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)  # 16-bit PNG, raw values

    if rgb is None:
        raise FileNotFoundError(f"Could not load RGB image: {rgb_path}")
    if depth_raw is None:
        raise FileNotFoundError(f"Could not load depth image: {depth_path}")

    depth = depth_raw.astype(np.float32) / FR1_INTRINSICS["depth_scale"]  # convert to meters

    return rgb, depth
