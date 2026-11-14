"""
tests/test_dwa_avoidance.py
Validates real-time reactive obstacle avoidance through tight corridors.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from src.local_planner_dwa import DWAPlanner

def generate_gap_obstacles():
    """Generates a randomized cluster of obstacles blocking the path each time."""
    num_obstacles = np.random.randint(4, 30)
    # Randomly scatter obstacles around X = [2.0, 3.0] and Y = [-0.4, 0.4]
    obs_x = np.random.uniform(0.4, 4.5, num_obstacles)
    obs_y = np.random.uniform(-1.2, 2.8, num_obstacles)

    return np.column_stack((obs_x, obs_y))

def main():
    print("Initializing Finer DWA Local Obstacle Avoidance Test...")
    
    current_state = [0.0, 0.0, 0.0, 0.0, 0.0] 
    goal = [5.0, 0.0]
    
    obstacles = generate_gap_obstacles()
    print(f"Generated {len(obstacles)} obstacles forming a tight gap.")

    config = {
        'max_speed': 1.0,
        'min_speed': 0.0,           
        'max_yawrate': 40.0,
        'max_accel': 0.5,
        'max_deltayawrate': 100.0,
        
        # Finer resolution for navigating tight gaps
        'v_resolution': 0.02,
        'yaw_resolution': 1.0, 
        
        'dt': 0.1,
        'predict_time': 2.0, # Increased prediction time to see through the gap
        'robot_radius': 0.15, # Physical footprint buffer for Raspberry Pi robot
        
        'to_goal_cost_gain': 1.5,
        'obstacle_cost_gain': 1.0, # Slightly relaxed so it doesn't fear the gap walls
        'speed_cost_gain': 1.0
    }

    planner = DWAPlanner(config)
    trajectory_history = [[current_state[0], current_state[1]]]
    
    plt.figure(figsize=(9, 6))
    
    for step in range(1000):
        distance_to_goal = np.hypot(current_state[0] - goal[0], current_state[1] - goal[1])
        if distance_to_goal < 0.1:
            print("Goal successfully reached and locked!")
            break

        best_u, best_traj = planner.plan(current_state, goal, obstacles)
        
        v, omega = best_u
        print(f"Step {step}: Vel (v) = {v:.2f} m/s, Angular Rate (omega) = {omega:.2f} rad/s")
        
        current_state[3] = v
        current_state[4] = omega
        current_state[2] += omega * config['dt']
        current_state[0] += v * np.cos(current_state[2]) * config['dt']
        current_state[1] += v * np.sin(current_state[2]) * config['dt']
        
        trajectory_history.append([current_state[0], current_state[1]])

    history_arr = np.array(trajectory_history)
    
    plt.plot(history_arr[:, 0], history_arr[:, 1], '-b', linewidth=2.5, label='Robot DWA Path')
    plt.scatter(obstacles[:, 0], obstacles[:, 1], color='red', s=80, label='Obstacles')
    plt.scatter(goal[0], goal[1], color='green', s=150, marker='*', label='Goal', zorder=5)
    plt.scatter(0.0, 0.0, color='black', s=100, label='Start', zorder=5)
    
    plt.title("Dynamic Window Approach (DWA) - Tight Gap Navigation")
    plt.xlabel("X (meters)")
    plt.ylabel("Y (meters)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.show()

if __name__ == "__main__":
    main()