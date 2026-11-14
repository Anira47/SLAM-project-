"""
feature_extraction.py
Detect and match ORB keypoints between two RGB frames.
"""

import cv2
import numpy as np


def detect_orb_features(image, n_features=1000):
    """
    Detect ORB keypoints and compute descriptors on a single image.

    Args:
        image: BGR or grayscale image (as loaded by cv2.imread)
        n_features: max number of features to detect

    Returns:
        keypoints: list of cv2.KeyPoint
        descriptors: np.ndarray of shape (N, 32), dtype uint8
    """
    orb = cv2.ORB_create(nfeatures=n_features)

    gray = image
    if len(image.shape) == 3:  # convert to grayscale if needed
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return keypoints, descriptors


def match_features(des1, des2, ratio_thresh=0.75):
    """
    Match ORB descriptors between two frames using brute-force Hamming distance
    with Lowe's ratio test to filter ambiguous matches.

    Args:
        des1, des2: descriptor arrays from detect_orb_features
        ratio_thresh: Lowe's ratio test threshold (lower = stricter)

    Returns:
        list of cv2.DMatch (good matches only)
    """
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for m_n in raw_matches:
        if len(m_n) != 2:
            continue
        m, n = m_n
        if m.distance < ratio_thresh * n.distance:
            good_matches.append(m)

    return good_matches
