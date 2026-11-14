"""
visual_odometry.py
RGB-D frame-to-frame pose estimation using PnP + RANSAC.
"""

import cv2
import numpy as np


def backproject_to_3d(kp, depth, K, max_depth=5.0, min_depth=0.1):
    """
    Back-project 2D keypoints into 3D points using a depth map and camera intrinsics.

    For each keypoint (u, v), look up its depth d, then compute the 3D point
    in the camera's coordinate frame:
        X = (u - cx) * d / fx
        Y = (v - cy) * d / fy
        Z = d

    Args:
        kp: list of cv2.KeyPoint
        depth: HxW depth map in meters (float32), aligned with the RGB image
        K: 3x3 camera intrinsic matrix
        max_depth, min_depth: valid depth range (meters) — filters out
            sensor noise/invalid readings (e.g. depth=0 means "no reading")

    Returns:
        points_3d: (N, 3) array of valid 3D points
        valid_indices: list of indices into `kp` that had valid depth
            (needed to keep 2D<->3D correspondences aligned later)
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    points_3d = []
    valid_indices = []

    h, w = depth.shape
    for i, k in enumerate(kp):
        u, v = k.pt  # sub-pixel keypoint location
        u_int, v_int = int(round(u)), int(round(v))

        # Bounds check (keypoint could be right at image edge)
        if u_int < 0 or u_int >= w or v_int < 0 or v_int >= h:
            continue

        d = depth[v_int, u_int]

        if d < min_depth or d > max_depth:
            continue  # invalid or out-of-range depth reading

        X = (u - cx) * d / fx
        Y = (v - cy) * d / fy
        Z = d

        points_3d.append([X, Y, Z])
        valid_indices.append(i)

    return np.array(points_3d, dtype=np.float64), valid_indices


def estimate_relative_pose(kp1, kp2, good_matches, depth1, K,
                             reprojection_error=4.0, confidence=0.999):
    """
    Estimate the relative camera pose (R, t) from frame1 to frame2 using PnP + RANSAC.

    We back-project frame1's matched keypoints into 3D (using frame1's depth map),
    then solve for the pose that maps those 3D points onto frame2's matched 2D
    keypoints. This gives the transform: X_cam2 = R @ X_cam1 + t

    Args:
        kp1, kp2: keypoints from frame1, frame2 (cv2.KeyPoint lists)
        good_matches: list of cv2.DMatch (from feature_extraction.match_features)
        depth1: depth map for frame1 (meters)
        K: 3x3 camera intrinsic matrix
        reprojection_error: RANSAC inlier threshold in pixels
        confidence: RANSAC confidence level

    Returns:
        R: 3x3 rotation matrix, or None if estimation failed
        t: 3x1 translation vector, or None if estimation failed
        inlier_matches: list of cv2.DMatch that were inliers (for visualization/debugging)
        num_valid_3d: how many matches had usable depth (diagnostic info)
    """
    # Step 1: back-project frame1's keypoints (only the ones involved in a match)
    matched_kp1 = [kp1[m.queryIdx] for m in good_matches]
    points_3d_all, valid_indices = backproject_to_3d(matched_kp1, depth1, K)

    if len(points_3d_all) < 6:
        # PnP needs at least 4 points minimum; we want more for a stable RANSAC estimate
        print(f"Not enough valid 3D points ({len(points_3d_all)}) for PnP.")
        return None, None, [], len(points_3d_all)

    # Step 2: gather the corresponding 2D points in frame2 (only for matches with valid depth)
    points_2d = np.array(
        [kp2[good_matches[i].trainIdx].pt for i in valid_indices],
        dtype=np.float64
    )

    # Step 3: solve PnP with RANSAC
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        objectPoints=points_3d_all,
        imagePoints=points_2d,
        cameraMatrix=K,
        distCoeffs=None,  # assuming images are already undistorted (TUM provides rectified images)
        reprojectionError=reprojection_error,
        confidence=confidence,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success or inliers is None:
        print("PnP RANSAC failed to find a solution.")
        return None, None, [], len(points_3d_all)

    R, _ = cv2.Rodrigues(rvec)  # convert rotation vector -> 3x3 rotation matrix
    t = tvec

    # Map inlier indices back to original good_matches for visualization
    inlier_matches = [good_matches[valid_indices[idx[0]]] for idx in inliers]

    return R, t, inlier_matches, len(points_3d_all)
