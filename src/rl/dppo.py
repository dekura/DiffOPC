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
# double ppo: both the epe measure points and the segment move.
# the epe meausre points are the points that are the center of the segments.
class PolygonEnv(gym.Env):
    def __init__(self,
                max_action,
                max_space,
                step_per_epoch,
                epe_weight,
                output_dir,
                vertices,
                target,
                litho,
                opc_model,
                evaluater,
                case_id,
                metadata,
                device,
                aim_logger=None
        ):
        super().__init__()
        self.step_per_epoch = step_per_epoch
        self.max_action = max_action
        metadata['max_action'] = max_action
        self.max_space = max_space
        self.epe_weight = epe_weight

        # set up the vertices
        self.vertices = vertices.clone().cpu()
        self.original_vertices = vertices.clone().cpu()
        metadata['original_vertices'] = self.original_vertices
        vertices_fixed_list = metadata['vertices_fixed_list']
        vertices_types = metadata['vertices_types']
        self.vertices_fixed_list = vertices_fixed_list
        self.vertices_types = vertices_types
        self.movable_indices = torch.where(~vertices_fixed_list)[0].cpu()
        self.num_movable_vertices = self.movable_indices.shape[0]

        # set up the measure points
        metadata['epe_points'] = metadata['center_epe_points'].clone().detach()
        metadata['epe_types'] = metadata['center_epe_types']
        self.measure_points = metadata['epe_points'].clone().detach().cpu()
        self.measure_points_types = metadata['epe_types']
        self.original_measure_points = metadata['epe_points'].clone().detach().cpu()
        assert self.measure_points.shape[0] == self.vertices.shape[0]
        self.measure_indices = torch.where(vertices_fixed_list)[0].cpu()
        self.num_measure_points = self.measure_indices.shape[0]
        self.total_points = self.num_movable_vertices + self.num_measure_points

        # set up OPC
        self.target = target
        self.litho = litho
        self.opc_model = opc_model
        self.case_id = case_id
        self.device = device
        self.evaluater = evaluater

        # set up logger and output dir
        self.aim_logger = aim_logger
        self.aim_logger['case_id'] = case_id
        self.aim_logger.experiment = f'case_{case_id}'
        self.output_dir = f'{output_dir}/case_{case_id}'
        os.makedirs(self.output_dir, exist_ok=True)
        self.csv_file = f'{self.output_dir}/case_{case_id}.csv'
        with open(self.csv_file, 'w+') as f:
            f.write('step,reward,max reward,eva l2,eva epe,min epe,pass@15,pass@1,oeva epe,min oepe,eva pvb,\n')

        self.step_count = 0
        self.total_step_count = 0
        self.max_reward = None
        self.previous_reward = None
        self.min_epe = None
        self.min_oepe = None


        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        log_file = f'{self.output_dir}/case_{case_id}.log'
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        # Create a list to store the action space for each movable vertex
        self.action_space_list = [self.max_action * 2 + 1] * self.total_points
        # Define observation space and action space
        self.observation_space = spaces.MultiDiscrete([self.max_space] * (self.total_points * 2))
        self.action_space = spaces.MultiDiscrete(self.action_space_list)
        # Create an action mask based on the movement type
        self.action_mask = torch.zeros_like(self.vertices)

        for i, vertex_type in enumerate(self.vertices_types):
            if vertex_type == 'H':
                if i in self.movable_indices:
                    self.action_mask[i, 0] = 1  # Allow horizontal movement
                elif i in self.measure_indices:
                    self.action_mask[i, 1] = 1 # Allow vertical movement for measurement points
                else:
                    raise ValueError(f"Vertex {i} is neither movable nor measurement point")
            else:
                if i in self.movable_indices:
                    self.action_mask[i, 1] = 1 # Allow vertical movement
                elif i in self.measure_indices:
                    self.action_mask[i, 0] = 1 # Allow horizontal movement for measurement points
                else:
                    raise ValueError(f"Vertex {i} is neither movable nor measurement point")
        logging.info(f"num movable vertices: {self.num_movable_vertices}")
        logging.info(f"num measure points: {self.num_measure_points}")
        logging.info(f"total points: {self.total_points}")
        metadata['action_mask'] = self.action_mask
        self.metadata = metadata
        meta_copy = copy.deepcopy(metadata)
        for key in meta_copy:
            if isinstance(meta_copy[key], torch.Tensor):
                meta_copy[key] = meta_copy[key].cpu()
        pickle.dump(meta_copy, open(f"{self.output_dir}/metadata_initial.pkl", "wb"))

    def get_reward(self, edge_params):
        edge_params = edge_params.to(self.device)
        loss, l2, epe, pvb, _, best_mask, _ = self.opc_model.solve(
            self.target, edge_params, self.metadata, case_id=self.case_id
        )
        return loss.item(), l2.item(), epe.item(), pvb.item(), best_mask

    def step(self, action):
        # Apply action to movable vertices based on the movement type
        if self.total_step_count == 0:
            action = torch.tensor(action, dtype=torch.float32)
            action = torch.full_like(action, self.max_action)
            print(f"action at step 0: {action}")
        else:
            action = torch.tensor(action, dtype=torch.float32)
        self.vertices[self.movable_indices] = self.original_vertices[self.movable_indices] + (action[self.movable_indices] - self.max_action).unsqueeze(1) * self.action_mask[self.movable_indices]
        self.measure_points[self.measure_indices] = self.original_measure_points[self.measure_indices] + (action[self.measure_indices] - self.max_action).unsqueeze(1) * self.action_mask[self.measure_indices]
        self.metadata['epe_points'] = self.measure_points.clone().detach().to(self.device)
        self.vertices = torch.clamp(self.vertices, min=0, max=self.max_space)

        # Calculate reward
        edge_params = vertices_to_edges(self.vertices, self.metadata['polygon_ids'])
        edge_params_bk = edge_params.clone().detach()
        def pass_k(arr, k):
            return (arr >= k).sum().item()

        # Add error catch here.
        loss, l2, epe, pvb, best_mask = self.get_reward(edge_params)
        try:
            eva_l2, eva_pvb, eva_epe, epe_list = self.evaluater.run(best_mask)
            self.aim_logger.track({'eval_l2': eva_l2, 'eval_pvb': eva_pvb, 'eval_epe': eva_epe}, step=self.total_step_count)
            logging.info(f"my case{self.case_id}; total: {self.total_step_count}, step {self.step_count}; Eva L2: {eva_l2:.2f}; Eva PVB: {eva_pvb:.2f};  pass@1: {pass_k(epe_list, 1)}/{self.num_measure_points}; Eva EPE: {eva_epe}; pass@2: {pass_k(epe_list, 2)}; pass@15: {pass_k(epe_list, 15)};")
            oeva_l2, oeva_pvb, oeva_epe, _ = evaluation.evaluate(best_mask, self.target, self.litho, check_consts=self.evaluater.check_consts, device=self.device, scale=1, shots=False)
            logging.info(f"o  case{self.case_id}; total: {self.total_step_count}, step {self.step_count}; Eva L2: {oeva_l2:.2f}; Eva PVB: {oeva_pvb:.2f}; Eva EPE: {oeva_epe}/{self.num_measure_points};")
            reward = -(eva_l2 + eva_epe * self.epe_weight)
            self.previous_reward = reward
        except Exception as e:
            logging.error(f"Error in get_reward: \n {e}")
            reward = self.previous_reward
            torch.save(edge_params_bk, f'{self.output_dir}/error_params_i{self.total_step_count}.pt')

        if self.total_step_count == 0:
            self.max_reward = reward
            self.previous_reward = reward
            self.min_epe = eva_epe
            self.min_oepe = oeva_epe
            torch.save(edge_params_bk, f'{self.output_dir}/edge_params_i{self.total_step_count}_r_{-reward:.2f}_l2_{eva_l2:.2f}_epe_{int(eva_epe)}.pt')
            torch.save(action, f'{self.output_dir}/action_i{self.total_step_count}_r_{-reward:.2f}_l2_{eva_l2:.2f}_epe_{int(eva_epe)}.pt')
            torch.save(epe_list, f'{self.output_dir}/epe_list_i{self.total_step_count}.pt')
            with open(self.csv_file, 'a+') as f:
                f.write(f"{self.total_step_count},{-reward},{self.max_reward},{eva_l2},{eva_epe},{self.min_epe},{pass_k(epe_list, 15)},{pass_k(epe_list, 1)},{oeva_epe},{self.min_oepe},{eva_pvb},\n")

        if reward > self.max_reward:
            self.max_reward = reward
            torch.save(edge_params_bk, f'{self.output_dir}/edge_params_i{self.total_step_count}_r_{-reward:.2f}_l2_{eva_l2:.2f}_epe_{int(eva_epe)}.pt')
            torch.save(action, f'{self.output_dir}/action_i{self.total_step_count}_r_{-reward:.2f}_l2_{eva_l2:.2f}_epe_{int(eva_epe)}.pt')
            torch.save(epe_list, f'{self.output_dir}/epe_list_i{self.total_step_count}.pt')
            with open(self.csv_file, 'a+') as f:
                f.write(f"{self.total_step_count},{-reward},{self.max_reward},{eva_l2},{eva_epe},{self.min_epe},{pass_k(epe_list, 15)},{pass_k(epe_list, 1)},{oeva_epe},{self.min_oepe},{eva_pvb},\n")
        if eva_epe < self.min_epe:
            self.min_epe = eva_epe
            save_path = f'{self.output_dir}/edge_params_i{self.total_step_count}_r_{-reward:.2f}_l2_{eva_l2:.2f}_epe_{int(eva_epe)}.pt'
            with open(self.csv_file, 'a+') as f:
                f.write(f"{self.total_step_count},{-reward},{self.max_reward},{eva_l2},{eva_epe},{self.min_epe},{pass_k(epe_list, 15)},{pass_k(epe_list, 1)},{oeva_epe},{self.min_oepe},{eva_pvb},\n")
            if not os.path.exists(save_path):
                torch.save(edge_params_bk, save_path)
                torch.save(action, f'{self.output_dir}/action_i{self.total_step_count}_r_{-reward:.2f}_l2_{eva_l2:.2f}_epe_{int(eva_epe)}.pt')
                torch.save(epe_list, f'{self.output_dir}/epe_list_i{self.total_step_count}.pt')
        if oeva_epe < self.min_oepe:
            self.min_oepe = oeva_epe
            save_path = f'{self.output_dir}/edge_params_i{self.total_step_count}_r_{-reward:.2f}_l2_{eva_l2:.2f}_epe_{int(eva_epe)}.pt'
            with open(self.csv_file, 'a+') as f:
                f.write(f"{self.total_step_count},{-reward},{self.max_reward},{eva_l2},{eva_epe},{self.min_epe},{pass_k(epe_list, 15)},{pass_k(epe_list, 1)},{oeva_epe},{self.min_oepe},{eva_pvb},\n")
            if not os.path.exists(save_path):
                torch.save(edge_params_bk, save_path)
                torch.save(action, f'{self.output_dir}/action_i{self.total_step_count}_r_{-reward:.2f}_l2_{eva_l2:.2f}_epe_{int(eva_epe)}.pt')
                torch.save(epe_list, f'{self.output_dir}/epe_list_i{self.total_step_count}.pt')

        self.aim_logger.track({'reward': -reward, 'max_reward': -self.max_reward, 'min_epe': self.min_epe, 'train_loss': loss, 'train_l2': l2, 'train_epe': epe, 'train_pvb': pvb}, step=self.total_step_count)
        logging.info(f"case{self.case_id}; total: {self.total_step_count}; step {self.step_count};  Train Reward: {-reward:.2f}; Max Reward: {-self.max_reward:.2f}; Min EPE: {self.min_epe}; Min OEPE: {self.min_oepe}; Train loss: {loss:.2f}; L2: {l2:.2f}; EPE: {epe:.2f}; PVB: {pvb:.2f};")

        # reward = reward.cpu()

        # Check if the episode is done
        done = False
        if self.step_count >= self.step_per_epoch:
            done = True

        # Return observation, reward, done, truncated, and info
        obs = torch.cat((self.vertices[self.movable_indices], self.measure_points[self.measure_indices]), dim=0).view(-1)


        self.step_count += 1
        self.total_step_count += 1
        return obs, reward, done, False, {}

    def reset(self,**kwargs):
        # Reset the environment and return initial observation
        self.step_count = 0
        self.vertices = self.original_vertices.clone().cpu()
        self.measure_points = self.original_measure_points.clone().cpu()
        self.metadata['epe_points'] = self.measure_points.clone().detach().to(self.device)
        obs = torch.cat((self.vertices[self.movable_indices], self.measure_points[self.measure_indices]), dim=0).view(-1)
        return obs, {}

