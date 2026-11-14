"""map_database.py
Stores KeyFrames and 3D MapPoints for Loop Closure and Optimization.
"""

import numpy as np


class KeyFrame:
    def __init__(self, frame_id, timestamp, rgb_path, depth_path, R, t, keypoints, descriptors):
        self.frame_id = frame_id
        self.timestamp = timestamp
        self.rgb_path = rgb_path
        self.depth_path = depth_path
        
        # Global pose
        self.R = R
        self.t = t
        
        # Feature data (needed for recognizing this place later)
        self.keypoints = keypoints
        self.descriptors = descriptors


class MapDatabase:
    def __init__(self):
        self.keyframes = []
    
    def add_keyframe(self, keyframe):
        """Add a new keyframe to the map."""
        self.keyframes.append(keyframe)
        
    def get_all_poses(self):
        """Retrieve all keyframe poses for trajectory plotting."""
        poses = []
        for kf in self.keyframes:
            poses.append((kf.timestamp, kf.R, kf.t))
        return poses
    
    def get_last_keyframe(self):
        if not self.keyframes:
            return None
        return self.keyframes[-1]