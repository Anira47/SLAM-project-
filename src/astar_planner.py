"""
src/astar_planner.py
Grid-based A* (A-Star) Global Path Planner for 2D Cost Maps.
"""

import numpy as np
import heapq

class AStarNode:
    def __init__(self, position, parent=None):
        self.position = position  # (x, z) grid indices
        self.parent = parent
        self.g = 0.0  
        self.h = 0.0  
        self.f = 0.0  

    def __lt__(self, other):
        return self.f < other.f

class AStarPlanner:
    def __init__(self, cost_map):
        self.cost_map = cost_map
        self.height, self.width = cost_map.shape
        self.motions = [
            (0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)
        ]

    def heuristic(self, pos1, pos2):
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def plan(self, start_idx, goal_idx):
        if not self._is_valid(start_idx) or not self._is_valid(goal_idx):
            return None

        start_node = AStarNode(start_idx)
        goal_node = AStarNode(goal_idx)
        open_list = []
        closed_set = set()

        heapq.heappush(open_list, start_node)
        g_costs = {start_idx: 0.0}

        while open_list:
            current_node = heapq.heappop(open_list)
            closed_set.add(current_node.position)

            if current_node.position == goal_node.position:
                return self._reconstruct_path(current_node)

            for motion in self.motions:
                neighbor_pos = (current_node.position[0] + motion[0], 
                                current_node.position[1] + motion[1])

                if not self._is_valid(neighbor_pos) or neighbor_pos in closed_set:
                    continue

                tentative_g_cost = current_node.g + motion[2]

                if neighbor_pos not in g_costs or tentative_g_cost < g_costs.get(neighbor_pos, float('inf')):
                    g_costs[neighbor_pos] = tentative_g_cost
                    neighbor_node = AStarNode(neighbor_pos, current_node)
                    neighbor_node.g = tentative_g_cost
                    neighbor_node.h = self.heuristic(neighbor_pos, goal_node.position)
                    neighbor_node.f = neighbor_node.g + neighbor_node.h
                    heapq.heappush(open_list, neighbor_node)

        return None

    def _is_valid(self, pos):
        x, z = pos
        if 0 <= x < self.width and 0 <= z < self.height:
            if self.cost_map[z, x] == 0:
                return True
        return False

    def _reconstruct_path(self, current_node):
        path = []
        while current_node is not None:
            path.append(current_node.position)
            current_node = current_node.parent
        return path[::-1]