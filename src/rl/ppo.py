import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from src.opc.utils import vertices_to_edges




# Define the environment
class PolygonEnv(gym.Env):
    def __init__(self,
                vertices,
                vertex_fixed_list,
                vertices_types,
                max_action,
                target,
                opc_model,
                case_id,
                metadata
        ):
        super().__init__()
        self.vertices = vertices.clone().cpu()
        self.vertex_fixed_list = vertex_fixed_list
        self.vertices_types = vertices_types
        self.max_action = max_action
        self.movable_indices = torch.where(~vertex_fixed_list)[0].cpu()
        self.num_movable_vertices = self.movable_indices.shape[0]
        self.target = target
        self.opc_model = opc_model
        self.case_id = case_id
        self.metadata = metadata

        # Create a list to store the action space for each movable vertex
        self.action_space_list = [self.max_action * 2 + 1] * self.num_movable_vertices
        # Define observation space and action space
        self.observation_space = spaces.MultiDiscrete([2048] * (self.num_movable_vertices * 2))
        self.action_space = spaces.MultiDiscrete(self.action_space_list)

        # Create an action mask based on the movement type
        self.action_mask = torch.zeros_like(self.vertices)
        for i, vertex_type in enumerate(self.vertices_types):
            if vertex_type == 'H':
                self.action_mask[i, 0] = 1  # Allow horizontal movement
            else:
                self.action_mask[i, 1] = 1  # Allow vertical movement

    def get_reward(self, edge_params):
        l2, _, _, _, _ = self.opc_model.solve(
            self.target, edge_params, self.metadata, case_id=self.case_id
        )
        return -l2.item()

    def step(self, action):
        # Apply action to movable vertices based on the movement type
        action = torch.tensor(action, dtype=torch.float32)
        self.vertices[self.movable_indices] += (action - self.max_action).unsqueeze(1) * self.action_mask[self.movable_indices]

        # Clip vertices within the range [0, 2048]
        self.vertices = torch.clamp(self.vertices, min=0, max=2048)

        # Calculate reward
        edge_params = vertices_to_edges(self.vertices, self.metadata['polygon_ids'])
        reward = self.get_reward(edge_params)
        print(f"Training Reward: {reward:.4f}")
        # reward = reward.cpu()

        # Check if the episode is done
        # done = torch.all(diff < 1e-2).item()
        done = False

        # Return observation, reward, done, truncated, and info
        obs = self.vertices[self.movable_indices].view(-1)
        return obs, reward, done, False, {}

    def reset(self,**kwargs):
        # Reset the environment and return initial observation
        return self.vertices[self.movable_indices].view(-1), {}

