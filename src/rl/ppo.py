import os
import copy
import torch
import pickle
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from src.opc.utils import vertices_to_edges
import src.opc.evaluation as evaluation
import logging




# Define the environment
class PolygonEnv(gym.Env):
    def __init__(self,
                vertices,
                vertex_fixed_list,
                vertices_types,
                max_action,
                total_rl_steps,
                target,
                litho,
                opc_model,
                case_id,
                metadata,
                device,
                aim_logger=None
        ):
        super().__init__()
        self.vertices = vertices.clone().cpu()
        self.vertex_fixed_list = vertex_fixed_list
        self.vertices_types = vertices_types
        self.total_rl_steps = total_rl_steps
        self.max_action = max_action
        self.movable_indices = torch.where(~vertex_fixed_list)[0].cpu()
        self.num_movable_vertices = self.movable_indices.shape[0]
        self.target = target
        self.litho = litho
        self.opc_model = opc_model
        self.case_id = case_id
        self.metadata = metadata
        self.max_reward = -1e10
        self.device = device
        self.aim_logger = aim_logger
        self.aim_logger['case_id'] = case_id
        self.aim_logger.experiment = f'case_{case_id}'
        self.output_dir = f'./outputs/case_{case_id}'
        self.step_count = 0
        self.previous_reward = None
        os.makedirs(self.output_dir, exist_ok=True)

        meta_copy = copy.deepcopy(metadata)
        for key in meta_copy:
            print(key)
            if isinstance(meta_copy[key], torch.Tensor):
                meta_copy[key] = meta_copy[key].cpu()
        pickle.dump(meta_copy, open(f"{self.output_dir}/metadata_initial.pkl", "wb"))

        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        log_file = f'{self.output_dir}/case_{case_id}.log'
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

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
        edge_params = edge_params.to(self.device)
        loss, l2, epe, pvb, _, best_mask, _ = self.opc_model.solve(
            self.target, edge_params, self.metadata, case_id=self.case_id
        )
        return -loss.item(), -l2.item(), -epe.item(), -pvb.item(), best_mask

    def step(self, action):
        # Apply action to movable vertices based on the movement type
        action = torch.tensor(action, dtype=torch.float32)
        self.vertices[self.movable_indices] += (action - self.max_action).unsqueeze(1) * self.action_mask[self.movable_indices]

        # Clip vertices within the range [0, 2048]
        self.vertices = torch.clamp(self.vertices, min=0, max=2048)


        # Calculate reward
        edge_params = vertices_to_edges(self.vertices, self.metadata['polygon_ids'])
        edge_params_bk = edge_params.clone().detach()
        # Add error catch here.
        try:
            loss, l2, epe, pvb, best_mask = self.get_reward(edge_params)
            reward = l2 + epe * 100
            self.previous_reward = reward
        except Exception as e:
            logging.error(f"Error in get_reward: {e}")
            reward = self.previous_reward
            torch.save(edge_params_bk, f'{self.output_dir}/error_params_i{self.step_count}.pt')

        self.aim_logger.track({'reward': -reward, 'max_reward': -self.max_reward, 'l2': -l2, 'epe': epe, 'pvb': -pvb}, step=self.step_count)
        logging.info(f"case{self.case_id}; step {self.step_count}; Training Reward: {reward:.2f}; Max Reward: {self.max_reward:.2f}; L2: {l2:.2f}; EPE: {epe:.2f}; PVBand: {pvb:.2f};")

        if reward > self.max_reward:
            self.max_reward = reward
            eva_l2, eva_pvb, eva_epe, eva_shot = evaluation.evaluate(best_mask, self.target, self.litho, device=self.device, scale=1, shots=False)
            torch.save(edge_params_bk, f'{self.output_dir}/edge_params_i{self.step_count}_r_{-reward:.2f}_epe_{int(eva_epe)}.pt')
            self.aim_logger.track({'eval_l2': eva_l2, 'eval_pvb': eva_pvb, 'eval_epe': eva_epe, 'eval_shot': eva_shot}, step=self.step_count)
            logging.info(f"case{self.case_id}; step {self.step_count}; Evaluation L2: {eva_l2:.2f}; Evaluation PVBand: {eva_pvb:.2f}; Evaluation EPE: {eva_epe:.2f}; Evaluation Shot: {eva_shot:.2f};")

        # reward = reward.cpu()

        # Check if the episode is done
        # done = torch.all(diff < 1e-2).item()
        done = False
        if self.step_count >= self.total_rl_steps:
            done = True

        # Return observation, reward, done, truncated, and info
        obs = self.vertices[self.movable_indices].view(-1)
        self.step_count += 1
        return obs, reward, done, False, {}

    def reset(self,**kwargs):
        # Reset the environment and return initial observation
        return self.vertices[self.movable_indices].view(-1), {}

