import gymnasium as gym
from gymnasium import spaces
import torch

class PolygonSegmentEnv(gym.Env):
    def __init__(self, initial_segments):
        super(PolygonSegmentEnv, self).__init__()
        self.segments = torch.tensor(initial_segments, dtype=torch.int32)
        self.num_segments = len(self.segments)
        
        # 动作空间：每个片段的终点坐标调整可以在 [-1, 0, 1]
        self.action_space = spaces.MultiDiscrete([3] * (self.num_segments * 2))  # 3 表示 [-1, 0, 1]
        
        # 状态空间：片段的终点坐标 (使用大的范围来表示所有可能的整数坐标)
        self.observation_space = spaces.MultiDiscrete([100] * (self.num_segments * 2))  # 根据需要调整范围
        
        # 设定初始状态
        self.state = self.segments[:, 1].clone()
        self.reset()
    
    def reset(self):
        self.state = self.segments[:, 1].clone()
        return self.state.flatten().numpy()
    
    def step(self, action):
        action_tensor = torch.tensor(action, dtype=torch.int32) - 1  # 将动作从 [0, 1, 2] 映射到 [-1, 0, 1]
        action_tensor = action_tensor.view(self.num_segments, 2)
        # 更新片段终点坐标
        self.state = self.state + action_tensor
        
        # 计算奖励函数，这里简单示例为终点坐标的总和负数
        reward = -torch.sum(self.state).item()
        
        # 检查是否达到终止条件，这里简单示例为固定步数
        done = False
        
        info = {}
        
        return self.state.flatten().numpy(), reward, done, info
    
    def render(self, mode='human'):
        pass

# 初始片段坐标：每个片段由起点和终点的坐标表示
initial_segments = [
    [(0, 0), (1, 1)], 
    [(1, 1), (2, 2)], 
    [(2, 2), (3, 3)]
]
env = PolygonSegmentEnv(initial_segments)
