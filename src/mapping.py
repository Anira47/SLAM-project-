
"""
mapping.py

Trajectory accumulation and Map Database management.
"""

import numpy as np

from src.map_database import KeyFrame, MapDatabase

from src.loop_closure import (
    detect_loop_closure,
    estimate_rgbd_loop_pose
)

from src.optimization import PoseGraphOptimizer


def compose_pose(prev_R, prev_t, rel_R, rel_t):
    """
    Compose a new global pose given the previous global pose
    and a relative transform.
    """

    new_R = prev_R @ rel_R
    new_t = prev_t + prev_R @ rel_t

    return new_R, new_t


def make_4x4_transform(R, t):
    """
    Convert 3x3 rotation and 3x1 translation
    into a 4x4 transformation matrix.
    """

    T = np.eye(4)

    T[:3, :3] = R
    T[:3, 3] = t.flatten()

    return T


def run_trajectory(
    frames,
    K,
    detect_fn,
    match_fn,
    pose_fn,
    frame_step=1,
    verbose=True
):
    """
    Run visual odometry across a sequence,
    accumulating global poses and KeyFrames.
    """

    from src.utils import load_rgbd_pair

    trajectory = []
    failed_frames = []

    # --------------------------------------------------------
    # Initialize Map Database and Pose Graph
    # --------------------------------------------------------

    map_db = MapDatabase()

    pgo = PoseGraphOptimizer()

    # --------------------------------------------------------
    # Initial camera pose
    # --------------------------------------------------------

    global_R = np.eye(3)
    global_t = np.zeros((3, 1))

    # --------------------------------------------------------
    # Frame indices
    # --------------------------------------------------------

    indices = list(
        range(
            0,
            len(frames),
            frame_step
        )
    )

    prev_rgb = None
    prev_depth = None
    prev_kp = None
    prev_des = None

    # --------------------------------------------------------
    # Keyframe configuration
    # --------------------------------------------------------

    KEYFRAME_INTERVAL = 10
    last_kf_idx = -KEYFRAME_INTERVAL

    # ========================================================
    # MAIN FRAME LOOP
    # ========================================================

    for count, idx in enumerate(indices):

        rgb_t, rgb_path, depth_t, depth_path = frames[idx]

        rgb, depth = load_rgbd_pair(
            rgb_path,
            depth_path
        )

        kp, des = detect_fn(rgb)

        # ====================================================
        # FIRST FRAME
        # ====================================================

        if count == 0:

            trajectory.append(
                (
                    rgb_t,
                    global_R.copy(),
                    global_t.copy()
                )
            )

            kf = KeyFrame(
                idx,
                rgb_t,
                rgb_path,
                depth_path,
                global_R.copy(),
                global_t.copy(),
                kp,
                des
            )

            map_db.add_keyframe(kf)

            # Add origin to pose graph
            T_global = make_4x4_transform(
                global_R,
                global_t
            )

            pgo.add_keyframe_pose(
                T_global
            )

            last_kf_idx = count

            prev_rgb = rgb
            prev_depth = depth
            prev_kp = kp
            prev_des = des

            continue

        # ====================================================
        # FEATURE MATCHING
        # ====================================================

        good_matches = match_fn(
            prev_des,
            des
        )

        if len(good_matches) < 10:

            failed_frames.append(idx)

            trajectory.append(
                (
                    rgb_t,
                    global_R.copy(),
                    global_t.copy()
                )
            )

            prev_rgb = rgb
            prev_depth = depth
            prev_kp = kp
            prev_des = des

            continue

        # ====================================================
        # RELATIVE POSE ESTIMATION
        # ====================================================

        R_rel, t_rel, inliers, num_valid_3d = pose_fn(
            prev_kp,
            kp,
            good_matches,
            prev_depth,
            K
        )

        # ====================================================
        # POSE FAILURE
        # ====================================================

        if R_rel is None:

            failed_frames.append(idx)

            trajectory.append(
                (
                    rgb_t,
                    global_R.copy(),
                    global_t.copy()
                )
            )

        # ====================================================
        # POSE SUCCESS
        # ====================================================

        else:

            # estimate_relative_pose returns:
            #
            # X_cam2 = R_rel @ X_cam1 + t_rel
            #
            # compose_pose expects the inverse convention,
            # so invert the relative transform.

            R_rel_inv = R_rel.T
            t_rel_inv = -R_rel.T @ t_rel

            global_R, global_t = compose_pose(
                global_R,
                global_t,
                R_rel_inv,
                t_rel_inv
            )

            trajectory.append(
                (
                    rgb_t,
                    global_R.copy(),
                    global_t.copy()
                )
            )

            # =================================================
            # KEYFRAME CREATION
            # =================================================

            if (
                count - last_kf_idx
            ) >= KEYFRAME_INTERVAL:

                kf = KeyFrame(
                    idx,
                    rgb_t,
                    rgb_path,
                    depth_path,
                    global_R.copy(),
                    global_t.copy(),
                    kp,
                    des
                )

                map_db.add_keyframe(kf)

                # ---------------------------------------------
                # Add keyframe to Pose Graph
                # ---------------------------------------------

                T_global = make_4x4_transform(
                    global_R,
                    global_t
                )

                current_kf_id = pgo.add_keyframe_pose(
                    T_global
                )

                last_kf_idx = count

                # =================================================
                # LOOP CLOSURE DETECTION
                # =================================================

                loop_kf, loop_matches = detect_loop_closure(
                    kf,
                    map_db,
                    match_fn
                )

                if loop_kf is not None:

                    if verbose:

                        print(
                            "\n*** LOOP CLOSURE CANDIDATE ***"
                        )

                        print(
                            f"Current Frame {kf.frame_id} "
                            f"matched with Past Frame "
                            f"{loop_kf.frame_id}"
                        )

                        print(
                            f"Visual matches: "
                            f"{len(loop_matches)}"
                        )

                    # =================================================
                    # RGB-D PnP VERIFICATION
                    # =================================================

                    R_loop, t_loop, num_inliers = (
                        estimate_rgbd_loop_pose(
                            loop_kf,
                            kf,
                            loop_matches,
                            K,
                            depth_scale=5000.0,
                            max_depth=5.0,
                            min_inliers=20
                        )
                    )

                    # =================================================
                    # LOOP CLOSURE ACCEPTED
                    # =================================================

                    if R_loop is not None:

                        if verbose:

                            print(
                                f"RGB-D PnP inliers: "
                                f"{num_inliers}"
                            )

                        # -------------------------------------------------
                        # Relative loop transform
                        #
                        # X_current =
                        #     R_loop @ X_past + t_loop
                        # -------------------------------------------------

                        T_rel_measured = make_4x4_transform(
                            R_loop,
                            t_loop
                        )

                        # Find old KeyFrame index
                        past_kf_id = map_db.keyframes.index(
                            loop_kf
                        )

                        # Add independently measured loop constraint
                        pgo.add_loop_closure_edge(
                            past_kf_id,
                            current_kf_id,
                            T_rel_measured,
                            weight=15.0
                        )

                        if verbose:

                            print(
                                f"Loop edge added: "
                                f"{past_kf_id} -> "
                                f"{current_kf_id}"
                            )

                        # =================================================
                        # POSE GRAPH OPTIMIZATION
                        # =================================================

                        optimized_poses = pgo.optimize(
                            max_iterations=50
                        )

                        if verbose:

                            print(
                                f"Pose graph optimized: "
                                f"{len(optimized_poses)} poses"
                            )

                        # -------------------------------------------------
                        # Update KeyFrame poses
                        # -------------------------------------------------

                        for i, opt_pose in enumerate(
                            optimized_poses
                        ):

                            map_db.keyframes[i].R = (
                                opt_pose[:3, :3].copy()
                            )

                            map_db.keyframes[i].t = (
                                opt_pose[:3, 3]
                                .reshape(3, 1)
                                .copy()
                            )

                        # -------------------------------------------------
                        # Update current tracking pose
                        # -------------------------------------------------

                        global_R = (
                            optimized_poses[-1]
                            [:3, :3]
                            .copy()
                        )

                        global_t = (
                            optimized_poses[-1]
                            [:3, 3]
                            .reshape(3, 1)
                            .copy()
                        )

                        trajectory[-1] = (
                            rgb_t,
                            global_R.copy(),
                            global_t.copy()
                        )

                        if verbose:

                            print(
                                "*** LOOP CLOSURE "
                                "ACCEPTED + PGO COMPLETE ***"
                            )

                    # =================================================
                    # LOOP CLOSURE REJECTED
                    # =================================================

                    else:

                        if verbose:

                            print(
                                "Loop candidate rejected: "
                                f"only {num_inliers} "
                                "RGB-D PnP inliers."
                            )

                # =================================================
                # NO LOOP CLOSURE CANDIDATE
                # =================================================

                else:

                    if verbose:

                        print(
                            f"KeyFrame added at frame {idx}. "
                            f"Database size: "
                            f"{len(map_db.keyframes)}"
                        )

        # ====================================================
        # UPDATE PREVIOUS FRAME
        # ====================================================

        prev_rgb = rgb
        prev_depth = depth
        prev_kp = kp
        prev_des = des

    # ========================================================
    # TRAJECTORY COMPLETE
    # ========================================================

    if verbose:

        print(
            f"\nTrajectory complete: "
            f"{len(trajectory)} poses, "
            f"{len(map_db.keyframes)} KeyFrames saved."
        )

    return (
        trajectory,
        failed_frames,
        map_db
    )

