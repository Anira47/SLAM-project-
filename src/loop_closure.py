"""
src/loop_closure.py

Visual loop-closure detection and independent RGB-D
relative-pose estimation between keyframes.
"""

import cv2
import numpy as np


# ============================================================
# LOOP CLOSURE CANDIDATE DETECTION
# ============================================================

def detect_loop_closure(
    current_kf,
    map_db,
    match_fn,
    min_matches=40,
    exclude_recent_n=5
):
    """
    Detect whether the current keyframe visually matches
    an older keyframe.

    This function only finds a loop-closure candidate.

    The actual geometric verification is performed separately
    by estimate_rgbd_loop_pose().
    """

    best_match_kf = None
    max_matches = 0
    best_matches = []

    n_keyframes = len(map_db.keyframes)

    # Not enough history for a meaningful loop
    if n_keyframes <= exclude_recent_n:
        return None, []

    # Ignore the most recent keyframes.
    # This prevents ordinary sequential frames from
    # being incorrectly classified as loops.
    candidate_keyframes = map_db.keyframes[:-exclude_recent_n]

    for past_kf in candidate_keyframes:

        if past_kf.descriptors is None:
            continue

        if current_kf.descriptors is None:
            continue

        matches = match_fn(
            past_kf.descriptors,
            current_kf.descriptors
        )

        if len(matches) > max_matches:

            max_matches = len(matches)

            best_match_kf = past_kf
            best_matches = matches

    if max_matches >= min_matches:
        return best_match_kf, best_matches

    return None, []


# ============================================================
# RGB-D GEOMETRIC VERIFICATION
# ============================================================

def estimate_rgbd_loop_pose(
    past_kf,
    current_kf,
    matches,
    K,
    depth_scale=5000.0,
    max_depth=5.0,
    min_inliers=20
):
    """
    Estimate the relative camera transform between two
    visually matched RGB-D keyframes.

    Geometry:

        X_current = R @ X_past + t

    We take:

        3D point from past keyframe
              +
        corresponding 2D point in current keyframe

    and solve:

        PnP + RANSAC

    The returned transform maps points from the
    past camera coordinate system into the current
    camera coordinate system.
    """

    if len(matches) < 6:
        return None, None, 0

    # --------------------------------------------------------
    # Load depth images
    # --------------------------------------------------------

    past_depth = cv2.imread(
        past_kf.depth_path,
        cv2.IMREAD_UNCHANGED
    )

    current_depth = cv2.imread(
        current_kf.depth_path,
        cv2.IMREAD_UNCHANGED
    )

    if past_depth is None:
        raise FileNotFoundError(
            f"Could not load depth image: "
            f"{past_kf.depth_path}"
        )

    if current_depth is None:
        raise FileNotFoundError(
            f"Could not load depth image: "
            f"{current_kf.depth_path}"
        )

    # Current depth is not directly required for PnP,
    # but loading it verifies that the RGB-D keyframe
    # is complete.
    _ = current_depth

    # --------------------------------------------------------
    # Camera intrinsics
    # --------------------------------------------------------

    fx = K[0, 0]
    fy = K[1, 1]

    cx = K[0, 2]
    cy = K[1, 2]

    height, width = past_depth.shape[:2]

    object_points = []
    image_points = []

    # --------------------------------------------------------
    # Convert matched past features into 3D
    # --------------------------------------------------------

    for match in matches:

        past_idx = match.queryIdx
        current_idx = match.trainIdx

        # Safety checks
        if past_idx >= len(past_kf.keypoints):
            continue

        if current_idx >= len(current_kf.keypoints):
            continue

        # Pixel location in past keyframe
        u, v = past_kf.keypoints[past_idx].pt

        u_int = int(round(u))
        v_int = int(round(v))

        if (
            u_int < 0
            or u_int >= width
            or v_int < 0
            or v_int >= height
        ):
            continue

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # TUM Freiburg depth is raw uint16.
        #
        # Real depth = raw depth / 5000
        # ----------------------------------------------------

        raw_depth = past_depth[v_int, u_int]

        depth = float(raw_depth) / depth_scale

        # Reject invalid depth
        if not np.isfinite(depth):
            continue

        if depth <= 0.1:
            continue

        if depth > max_depth:
            continue

        # ----------------------------------------------------
        # Back-project pixel -> 3D camera coordinate
        # ----------------------------------------------------

        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth

        object_points.append([
            x,
            y,
            z
        ])

        # ----------------------------------------------------
        # Corresponding pixel in current keyframe
        # ----------------------------------------------------

        current_u, current_v = (
            current_kf.keypoints[current_idx].pt
        )

        image_points.append([
            current_u,
            current_v
        ])

    # --------------------------------------------------------
    # Need enough 3D-2D correspondences
    # --------------------------------------------------------

    if len(object_points) < 6:
        return None, None, 0

    object_points = np.asarray(
        object_points,
        dtype=np.float32
    )

    image_points = np.asarray(
        image_points,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # PnP + RANSAC
    # --------------------------------------------------------

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points,
        image_points,
        K,
        None,
        iterationsCount=200,
        reprojectionError=3.0,
        confidence=0.99,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success or inliers is None:
        return None, None, 0

    num_inliers = len(inliers)

    # --------------------------------------------------------
    # Geometric verification
    # --------------------------------------------------------

    if num_inliers < min_inliers:
        return None, None, num_inliers

    # --------------------------------------------------------
    # Convert Rodrigues vector -> rotation matrix
    # --------------------------------------------------------

    R, _ = cv2.Rodrigues(rvec)

    t = tvec.reshape(3, 1)

    return R, t, num_inliers