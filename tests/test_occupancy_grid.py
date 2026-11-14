"""
tests/test_occupancy_grid.py
Validates the Map Representation pipeline: Ground extraction, Occupancy Grid, and Cost Map.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from src.map_representation import MapRepresentation

def generate_mock_slam_map():
    """Generates a mock 3D sparse SLAM point cloud of a room with a floor and walls."""
    points = []
    
    # 1. Generate Floor (should be filtered out by ground plane extraction)
    for x in np.arange(-2.0, 2.0, 0.1):
        for z in np.arange(0.0, 4.0, 0.1):
            points.append([x, 0.3, z])  # y=0.3 is below the threshold (floor)

    # 2. Generate Walls (Obstacles)
    for x in np.arange(-2.0, 2.0, 0.05):
        points.append([x, 0.0, 4.0]) # Back wall
    for z in np.arange(0.0, 4.0, 0.05):
        points.append([-2.0, 0.0, z]) # Left wall
        points.append([2.0, 0.0, z])  # Right wall
        
    # 3. Generate a random obstacle in the middle of the room
    for x in np.arange(-0.2, 0.2, 0.05):
        for z in np.arange(1.8, 2.2, 0.05):
            points.append([x, -0.1, z])

    return np.array(points)

def main():
    print("Loading Sparse 3D SLAM Map...")
    raw_points = generate_mock_slam_map()
    
    # Initialize Map Representation (5cm resolution, 20cm inflation radius)
    mapper = MapRepresentation(resolution=0.05, inflation_radius=0.20)
    
    print("1. Extracting Ground Plane...")
    obstacles = mapper.extract_ground_plane(raw_points, y_threshold=0.2)
    
    print("2. Generating 2D Occupancy Grid...")
    occupancy_grid, extents = mapper.generate_occupancy_grid(obstacles)
    
    print("3. Generating Inflated Cost Map...")
    cost_map = mapper.generate_cost_map(occupancy_grid)
    
    # Plotting the results
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Plot Occupancy Grid
    axes[0].imshow(occupancy_grid, cmap='binary', origin='lower')
    axes[0].set_title("2D Occupancy Grid Map")
    axes[0].set_xlabel("X (Grid Cells)")
    axes[0].set_ylabel("Z (Grid Cells)")
    
    # Plot Cost Map
    axes[1].imshow(cost_map, cmap='Reds', origin='lower')
    axes[1].set_title("Inflated Cost Map (For Navigation)")
    axes[1].set_xlabel("X (Grid Cells)")
    axes[1].set_ylabel("Z (Grid Cells)")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()