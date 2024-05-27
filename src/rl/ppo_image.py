import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from src.opc.utils import vertices_to_edges
import logging


import torch.nn as nn

class CustomCNN(nn.Module):
    def __init__(self):
        super(CustomCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=2)
        self.fc1 = nn.Linear(64 * 6 * 6, 128)  # Adjust this according to the output size of conv layers
        self.fc2 = nn.Linear(128, 64)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class PolygonEnv(gym.Env):
    def __init__(self, vertices, vertex_fixed_list, vertices_types, max_action, target, opc_model, case_id, metadata, logger):
        super().__init__()
        # Initialize environment parameters as before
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
        self.logger = logger

        # Initialize image-related parameters
        self.image_shape = (3, 64, 64)  # Example image shape (C, H, W)
        self.cnn = CustomCNN()

        # Define observation space and action space
        obs_space_shape = self.num_movable_vertices * 2 + 64  # Additional 64 dimensions for image features
        self.observation_space = spaces.Box(low=0, high=2048, shape=(obs_space_shape,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([self.max_action * 2 + 1] * self.num_movable_vertices)

        # Create an action mask based on the movement type
        self.action_mask = torch.zeros_like(self.vertices)
        for i, vertex_type in enumerate(self.vertices_types):
            if vertex_type == 'H':
                self.action_mask[i, 0] = 1  # Allow horizontal movement
            else:
                self.action_mask[i, 1] = 1  # Allow vertical movement

    def get_image_features(self, image):
        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)  # Add batch dimension
        return self.cnn(image).squeeze(0)  # Remove batch dimension after CNN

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

        # Check if the episode is done
        done = False

        # Get image features (replace with your actual image input)
        image = np.random.rand(*self.image_shape)  # Example image
        image_features = self.get_image_features(image).detach().numpy()

        # Combine vertex positions and image features into the observation
        obs = np.concatenate((self.vertices[self.movable_indices].view(-1).numpy(), image_features))
        return obs, reward, done, False, {}

    def reset(self, **kwargs):
        # Reset the environment and return initial observation
        # Get image features (replace with your actual image input)
        image = np.random.rand(*self.image_shape)  # Example image
        image_features = self.get_image_features(image).detach().numpy()

        obs = np.concatenate((self.vertices[self.movable_indices].view(-1).numpy(), image_features))
        return obs, {}




from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class CustomPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, *args, **kwargs):
        super(CustomPolicy, self).__init__(observation_space, action_space, lr_schedule, *args, **kwargs)

        self.cnn = CustomCNN()

        # Replace the features extractor
        self.features_extractor = BaseFeaturesExtractor(observation_space, features_dim=64 + self.num_movable_vertices * 2)
        self.features_dim = 64 + self.num_movable_vertices * 2  # Update the features dimension

        # Create a new MLP network for the policy and value networks
        self.mlp_extractor = self._build_mlp_extractor()
        self.action_net = self._build_action_net()
        self.value_net = self._build_value_net()

    def extract_features(self, obs):
        # Split the observation into vertex positions and image features
        vertex_positions = obs[:, :self.num_movable_vertices * 2]
        image_features = obs[:, self.num_movable_vertices * 2:]
        image_features = self.cnn(image_features)  # Pass image features through CNN
        return torch.cat((vertex_positions, image_features), dim=1)



if __name__ == "__main__":
    # Instantiate the environment and the custom policy
    env = PolygonEnv(vertices, vertex_fixed_list, vertices_types, max_action, target, opc_model, case_id, metadata, logger)
    model = PPO(CustomPolicy, env, verbose=1)
    model.learn(total_timesteps=10000)
