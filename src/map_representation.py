"""
src/map_representation.py
Converts 3D point clouds into a 2D Occupancy Grid and Inflated Cost Map.
"""

import numpy as np
import cv2

class MapRepresentation:
    def __init__(self, resolution=0.05, inflation_radius=0.15):
        """
        resolution: Physical size of each grid cell in meters (e.g., 0.05m = 5cm).
        inflation_radius: How much to artificially expand obstacles (in meters) for safety.
        """
        self.resolution = resolution
        self.inflation_radius = inflation_radius

    def extract_ground_plane(self, points, y_threshold=0.2):
        """
        Filters out the ground plane from the Sparse 3D SLAM map.
        Assumes the Y-axis represents up/down (height).
        """
        if len(points) == 0:
            return points

        # Isolate the Y coordinates (height)
        y_coords = points[:, 1]
        
        # Keep points that are above the floor threshold (these are the obstacles)
        obstacle_mask = y_coords < y_threshold
        obstacles = points[obstacle_mask]
        
        return obstacles

    def generate_occupancy_grid(self, obstacles):
        """
        Projects 3D obstacles onto a 2D X-Z grid map.
        Returns the binary grid and the physical map boundaries.
        """
        if len(obstacles) == 0:
            return None, None

        # Extract X (left/right) and Z (forward/backward) coordinates
        x_coords = obstacles[:, 0]
        z_coords = obstacles[:, 2]

        # Shift coordinates so the minimum value starts at grid index [0, 0]
        min_x, min_z = x_coords.min(), z_coords.min()
        
        x_indices = ((x_coords - min_x) / self.resolution).astype(np.int32)
        z_indices = ((z_coords - min_z) / self.resolution).astype(np.int32)

        # Determine grid dimensions
        width = x_indices.max() + 1
        height = z_indices.max() + 1

        # Create an empty grid (0 = free space, 1 = occupied)
        grid = np.zeros((height, width), dtype=np.uint8)
        
        # Mark obstacle locations
        grid[z_indices, x_indices] = 1

        # Save the physical boundaries for the path planner
        
        # Align the metric boundaries with the actual grid-cell indices.
        max_grid_x = min_x + (width - 1) * self.resolution
        max_grid_z = min_z + (height - 1) * self.resolution

        extents = [min_x, max_grid_x, min_z, max_grid_z]
         
        
        return grid, extents

    def generate_cost_map(self, occupancy_grid):
        """
        Inflates the obstacles in the occupancy grid to create a safe Cost Map.
        """
        if occupancy_grid is None:
            return None

        # Calculate how many grid cells make up the inflation radius
        kernel_size = int(np.ceil(self.inflation_radius / self.resolution))
        
        # Ensure the kernel size is odd for OpenCV
        if kernel_size % 2 == 0:
            kernel_size += 1
            
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Dilate (inflate) the obstacles
        cost_map = cv2.dilate(occupancy_grid, kernel, iterations=1)
        
        return cost_map