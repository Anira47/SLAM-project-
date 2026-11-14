"""
src/rrt_star_planner.py
Robust RRT* Global Path Planner for 2D Cost Maps.
"""

import numpy as np

class RRTStarNode:
    def __init__(self, position):
        self.position = position  # (x, z) grid indices
        self.parent = None
        self.cost = 0.0

class RRTStarPlanner:
    def __init__(self, cost_map, step_size=2.0, max_iter=1000, search_radius=5.0):
        self.cost_map = cost_map
        self.height, self.width = cost_map.shape
        self.step_size = step_size
        self.max_iter = max_iter
        self.search_radius = search_radius

    def plan(self, start_idx, goal_idx):
        if not self._is_valid(start_idx) or not self._is_valid(goal_idx):
            print("RRT* Error: Start or Goal position is invalid or inside an obstacle.")
            return None

        start_node = RRTStarNode(start_idx)
        goal_node = RRTStarNode(goal_idx)
        node_list = [start_node]

        for i in range(self.max_iter):
            # Sample random point with goal bias (15% chance)
            if np.random.rand() < 0.15:
                rand_pos = goal_idx
            else:
                rand_pos = (
                    np.random.randint(0, self.width),
                    np.random.randint(0, self.height)
                )

            nearest_node = self._get_nearest_node(node_list, rand_pos)
            new_pos = self._steer(nearest_node.position, rand_pos, self.step_size)

            if self._is_collision_free(nearest_node.position, new_pos):
                new_node = RRTStarNode(new_pos)
                new_node.parent = nearest_node
                new_node.cost = nearest_node.cost + np.linalg.norm(np.array(new_pos) - np.array(nearest_node.position))

                # Rewiring step (RRT*)
                neighbors = self._get_neighbors(node_list, new_pos, self.search_radius)
                min_cost = new_node.cost
                best_parent = nearest_node

                for n in neighbors:
                    if self._is_collision_free(n.position, new_pos):
                        potential_cost = n.cost + np.linalg.norm(np.array(new_pos) - np.array(n.position))
                        if potential_cost < min_cost:
                            best_parent = n
                            min_cost = potential_cost

                new_node.parent = best_parent
                new_node.cost = min_cost
                node_list.append(new_node)

                # Check if we can connect directly to the goal
                if np.linalg.norm(np.array(new_pos) - np.array(goal_idx)) <= self.step_size:
                    if self._is_collision_free(new_pos, goal_idx):
                        goal_node.parent = new_node
                        goal_node.cost = new_node.cost + np.linalg.norm(np.array(goal_idx) - np.array(new_pos))
                        return self._reconstruct_path(goal_node)

        print("RRT* failed to reach the goal within max iterations.")
        return None

    def _get_nearest_node(self, node_list, pos):
        distances = [np.linalg.norm(np.array(n.position) - np.array(pos)) for n in node_list]
        return node_list[np.argmin(distances)]

    def _steer(self, from_pos, to_pos, step_size):
        from_pos = np.array(from_pos, dtype=float)
        to_pos = np.array(to_pos, dtype=float)
        direction = to_pos - from_pos
        distance = np.linalg.norm(direction)
        if distance <= step_size:
            return (int(round(to_pos[0])), int(round(to_pos[1])))
        direction = direction / distance
        new_pos = from_pos + direction * step_size
        return (int(round(new_pos[0])), int(round(new_pos[1])))

    def _is_collision_free(self, pos1, pos2):
        """Robust line-of-sight collision checking across grid cells."""
        x1, z1 = pos1
        x2, z2 = pos2
        
        # Check boundary validity first
        if not (0 <= x1 < self.width and 0 <= z1 < self.height and 0 <= x2 < self.width and 0 <= z2 < self.height):
            return False

        num_steps = int(np.ceil(np.linalg.norm(np.array(pos1) - np.array(pos2))))
        if num_steps == 0:
            return self._is_valid(pos2)

        x_vals = np.linspace(x1, x2, num_steps)
        z_vals = np.linspace(z1, z2, num_steps)

        for x, z in zip(x_vals, z_vals):
            ix, iz = int(round(x)), int(round(z))
            if not (0 <= ix < self.width and 0 <= iz < self.height):
                return False
            # Any non-zero cost map cell is an obstacle
            if self.cost_map[iz, ix] > 0:
                return False
        return True

    def _is_valid(self, pos):
        x, z = pos
        if 0 <= x < self.width and 0 <= z < self.height:
            if self.cost_map[z, x] == 0:
                return True
        return False

    def _get_neighbors(self, node_list, pos, radius):
        return [n for n in node_list if np.linalg.norm(np.array(n.position) - np.array(pos)) <= radius]

    def _reconstruct_path(self, goal_node):
        path = []
        current = goal_node
        while current is not None:
            path.append(current.position)
            current = current.parent
        return path[::-1]