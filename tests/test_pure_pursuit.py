"""
tests/test_pure_pursuit.py
Validates the Pure Pursuit motion controller by tracking a simulated curved path.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from src.motion_controller import PurePursuitController

def generate_curved_path():
    """Generates a sine-wave shaped path for the robot to track."""
    x = np.linspace(0, 10, 50)
    y = np.sin(x) * 2.0
    return list(zip(x, y))

def main():
    print("Initializing Pure Pursuit Path Tracking Test...")
    
    # Generate the global path
    global_path = generate_curved_path()
    
    # Robot initial state: [x, y, theta]
    # Intentionally offset the starting Y and Theta so it has to correct its course
    current_pose = [0.0, -1.0, np.pi/4] 
    
    config = {
        'lookahead_distance': 0.8,
        'max_v': 1.0,
        'max_w': 2.0,
        'goal_tolerance': 0.2
    }
    
    controller = PurePursuitController(config)
    
    dt = 0.1 # Simulation time step
    trajectory_history = [current_pose.copy()]
    
    plt.figure(figsize=(10, 6))
    
    # Simulation loop
    for step in range(300):
        v, omega, reached_goal = controller.compute_velocity(current_pose, global_path)
        
        if reached_goal:
            print(f"Goal successfully reached in {step} steps!")
            break
            
        # Apply kinematic motion update
        current_pose[2] += omega * dt
        current_pose[0] += v * np.cos(current_pose[2]) * dt
        current_pose[1] += v * np.sin(current_pose[2]) * dt
        
        trajectory_history.append(current_pose.copy())

    # Data extraction for plotting
    history_arr = np.array(trajectory_history)
    path_arr = np.array(global_path)
    
    # Plotting Results
    plt.plot(path_arr[:, 0], path_arr[:, 1], '--r', linewidth=2, label='Target Global Path')
    plt.plot(history_arr[:, 0], history_arr[:, 1], '-b', linewidth=2.5, label='Robot Executed Trajectory')
    
    plt.scatter(path_arr[-1, 0], path_arr[-1, 1], color='green', s=150, marker='*', label='Goal', zorder=5)
    plt.scatter(trajectory_history[0][0], trajectory_history[0][1], color='black', s=100, label='Start', zorder=5)
    
    plt.title("Pure Pursuit Motion Control Tracking")
    plt.xlabel("X (meters)")
    plt.ylabel("Y (meters)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.show()

if __name__ == "__main__":
    main()