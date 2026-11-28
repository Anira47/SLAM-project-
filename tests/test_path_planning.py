"""
tests/test_path_planning.py
Validates the A* Global Path Planner on a synthetic 2D Cost Map.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from src.astar_planner import AStarPlanner

def create_mock_cost_map(width=50, height=50):
    """Creates a 50x50 grid with some predefined obstacles."""
    cost_map = np.zeros((height, width), dtype=np.uint8)
    
    # Create some linear walls
    cost_map[10:40, 20] = 1
    cost_map[10, 20:40] = 1
    
    # Create a U-shaped trap
    cost_map[30:45, 35] = 1
    cost_map[45, 35:45] = 1
    cost_map[30:45, 45] = 1
    
    return cost_map

def main():
    print("Initializing Mock Cost Map...")
    cost_map = create_mock_cost_map()
    
    # Define Start and Goal (X, Z)
    start = (5, 5)
    goal = (40, 35)
    
    print(f"Planning path from {start} to {goal}...")
    planner = AStarPlanner(cost_map)
    path = planner.plan(start, goal)
    
    if path:
        print(f"Path found! Length: {len(path)} waypoints.")
        
        # Unpack the path for plotting
        path_x = [p[0] for p in path]
        path_z = [p[1] for p in path]
        
        plt.figure(figsize=(8, 8))
        # Plot the cost map
        plt.imshow(cost_map, cmap='binary', origin='lower')
        
        # Plot the calculated path
        plt.plot(path_x, path_z, color='blue', linewidth=2, label='A* Global Path')
        
        # Plot start and goal points
        plt.scatter(start[0], start[1], color='green', s=100, label='Start', zorder=5)
        plt.scatter(goal[0], goal[1], color='red', s=100, label='Goal', zorder=5)
        
        plt.title("A* Global Path Planning")
        plt.xlabel("X (Grid Cells)")
        plt.ylabel("Z (Grid Cells)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    else:
        print("Failed to find a path.")

if __name__ == "__main__":
    main()