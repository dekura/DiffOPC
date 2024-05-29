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
        self.fc1 = nn.Linear(64 * 15 * 15, 128)  # Adjust this according to the output size of conv layers

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return x

class PolygonEnv(gym.Env):
    def __init__(self, vertices, vertex_fixed_list, vertices_types, max_action, target, opc_model, case_id, metadata, logger):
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
        self.logger = logger

        self.image_shape = (3, 64, 64)
        self.cnn = CustomCNN()

        obs_space_shape = self.num_movable_vertices * 2 + 128
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_space_shape,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([self.max_action * 2 + 1] * self.num_movable_vertices)

        self.action_mask = torch.zeros_like(self.vertices)
        for i, vertex_type in enumerate(self.vertices_types):
            if vertex_type == 'H':
                self.action_mask[i, 0] = 1
            else:
                self.action_mask[i, 1] = 1

    def get_image_features(self, image):
        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        return self.cnn(image).squeeze(0)

    def step(self, action):
        action = torch.tensor(action, dtype=torch.float32)
        self.vertices[self.movable_indices] += (action - self.max_action).unsqueeze(1) * self.action_mask[self.movable_indices]
        self.vertices = torch.clamp(self.vertices, min=0, max=2048)
        edge_params = vertices_to_edges(self.vertices, self.metadata['polygon_ids'])
        reward = self.get_reward(edge_params)
        print(f"Training Reward: {reward:.4f}")
        done = False
        image = self.opc_model.get_image(self.case_id)
        image_features = self.get_image_features(image).detach().numpy()
        obs = np.concatenate((self.vertices[self.movable_indices].view(-1).numpy(), image_features))
        return obs, reward, done, False, {}

    def reset(self, **kwargs):
        image = self.opc_model.get_image(self.case_id)
        image_features = self.get_image_features(image).detach().numpy()
        obs = np.concatenate((self.vertices[self.movable_indices].view(-1).numpy(), image_features))
        return obs, {}

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class CustomPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, *args, **kwargs):
        super(CustomPolicy, self).__init__(observation_space, action_space, lr_schedule, *args, **kwargs)
        self.cnn = CustomCNN()
        self.features_extractor = BaseFeaturesExtractor(observation_space, features_dim=128 + self.num_movable_vertices * 2)
        self.features_dim = 128 + self.num_movable_vertices * 2
        self.mlp_extractor = self._build_mlp_extractor()
        self.action_net = self._build_action_net()
        self.value_net = self._build_value_net()

    def extract_features(self, obs):
        vertex_positions = obs[:, :self.num_movable_vertices * 2]
        image_features = obs[:, self.num_movable_vertices * 2:]
        image_features = self.cnn(image_features)
        return torch.cat((vertex_positions, image_features), dim=1)

if __name__ == "__main__":
    # Placeholder variables; replace these with actual values
    vertices = torch.rand((10, 2))
    vertex_fixed_list = torch.tensor([False] * 10)
    vertices_types = ['H', 'H', 'V', 'V', 'H', 'H', 'V', 'V', 'H', 'H']
    max_action = 5
    target = None
    opc_model = None
    case_id = None
    metadata = {'polygon_ids': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}
    logger = logging.getLogger()

    env = PolygonEnv(vertices, vertex_fixed_list, vertices_types, max_action, target, opc_model, case_id, metadata, logger)
    model = PPO(CustomPolicy, env, verbose=1)
    model.learn(total_timesteps=10000)
