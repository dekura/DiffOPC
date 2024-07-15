"""
Author: Guojin Chen @ CUHK-CSE
Homepage: https://gjchen.me
Date: 2024-07-07 11:05:50
LastEditTime: 2024-07-14 15:49:43
Contact: cgjcuhk@gmail.com
Description: extract features from the RL results and LLM labels
"""
import os
import re
import json
import torch
import pickle
import numpy as np
import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
from src.llm.utils import get_best_epe_action, vertices_to_edges, get_vertices_by_action
from src.llm.utils import convert_to_standard_types, visualize_measures_center_epe

def tensor_to_standard_polygons(vertices, polygon_ids):
    total_polygons = torch.unique(polygon_ids).shape[0]
    polygons = []
    for polygon_id in range(total_polygons):
        polygon = vertices[polygon_ids ==  polygon_id].tolist()
        polygons.append(polygon)
    return polygons


def start_corner_seg(mp_type, mp_next_type):
    if mp_next_type is None:
        return False
    else:
        mp_type = mp_type.replace('C', '')
        mp_next_type = mp_next_type.replace('C', '')
        if mp_type == mp_next_type:
            return True
        else:
            return False

def end_corner_seg(mp_type, mp_next_type):
    if mp_next_type is None:
        return True
    else:
        mp_type = mp_type.replace('C', '')
        mp_next_type = mp_next_type.replace('C', '')
        if mp_type == mp_next_type:
            return False
        else:
            return True


def opt_vel_dist(original_mp, opt_mp):
    length = np.linalg.norm(np.array(opt_mp) - np.array(original_mp))
    dist = np.array(opt_mp) - np.array(original_mp)
    vel = (dist / length) if length > 0 else np.array([0, 0])
    return vel.astype(np.int32).tolist(), dist.astype(np.int32).tolist()

def opt_K_D(mp_velocity, opt_velocity, dist):
    mp_velocity = np.array(mp_velocity, dtype=np.float32)
    opt_velocity = np.array(opt_velocity, dtype=np.float32)
    dist = np.array(dist, dtype=np.float32)
    length = np.linalg.norm(opt_velocity)
    if length == 0:
        K = 0
        D = 0
    else:
        # print(f"mp_velocity: {mp_velocity}, opt_velocity: {opt_velocity}, dist: {dist}")
        K = np.divide(opt_velocity, mp_velocity, out=np.zeros_like(opt_velocity), where=mp_velocity!=0)
        K = K[K != 0][0]
        D = np.linalg.norm(dist)
        K = int(K)
        D = int(D)
    return K, D


# def find_segment(min_y, max_y, c, Y):
#     if Y < min_y or Y > max_y:
#         raise ValueError("Y is out of the range [min_y, max_y]")
#     # Calculate the size of each segment
#     segment_size = (max_y - min_y) / c
#     # Find which segment Y falls into
#     Y_c = int((Y - min_y) / segment_size) + 1
#     # Handle the edge case where Y == max_y
#     if Y == max_y:
#         Y_c = c
#     return Y_c

def find_segment(min_y, max_y, c, Y):
    if Y < min_y or Y > max_y:
        raise ValueError("Y is out of the range [min_y, max_y]")
    # Calculate the size of each segment
    segment_size = (max_y - min_y) / (c - 1)
    # Find which segment Y falls into
    if Y == 0:
        Y_c = 0
    elif Y < 0:
        Y_c = int(Y / segment_size) - 1
    else:
        Y_c = int(Y  / segment_size) + 1
    if Y == max_y:
        Y_c = (c - 1) / 2
    if Y == min_y:
        Y_c = -(c - 1) / 2
    # Handle the edge case where Y == max_y
    return Y_c

def opt_Y(K, D, y_cond):
    min_y = -20
    max_y = 20
    pattern = r"^\d+"
    if y_cond == 'yeqk':
        Y = K
    elif 'yeqkd' in y_cond:
        match = re.match(pattern, y_cond)
        match = int(match.group(0))
        KD = K * D
        Y_c = find_segment(min_y, max_y, match, KD)
        Y = Y_c
    else:
        raise ValueError(f"y_cond: {y_cond} not supported")
    return Y



def list_case_folders(directory):
    case_folders = [folder for folder in os.listdir(directory) if os.path.isdir(os.path.join(directory, folder)) and folder.startswith('case_')]
    return case_folders

class FeatureByLLM:
    def __init__(
        self,
        rl_results_dir,
        llm_results_dir,
        dataset_name,
        rltag='dppo',
        feature_tag='feature_by_llm',
        y_cond='5yeqkd',
        feature_save_dir=None
        ):
        self.rl_results_dir = rl_results_dir
        self.llm_results_dir = llm_results_dir
        self.cases_dirs = list_case_folders(rl_results_dir)
        self.total_cases = len(self.cases_dirs)
        self.rltag = rltag
        self.feature_tag = feature_tag
        self.dataset_name = dataset_name
        self.y_cond = y_cond
        self.feature_save_dir = feature_save_dir

    def find_llm_feature(self, case_id, epe_id):
        feat_file = f"{self.llm_results_dir}/case_{case_id}_epe_{epe_id}.json"
        if os.path.exists(feat_file):
            with open(feat_file) as f:
                features = json.load(f)
                return features
        else:
            raise FileNotFoundError(f"File {feat_file} not found")

    def extract_features(self, save_img=False):
        for case_id in range(1, self.total_cases + 1):
            self.extract_case_features(case_id, save_img)

    def extract_case_features(
        self,
        case_id,
        save_img=False):
        save_dir = f"{self.feature_save_dir}/{self.dataset_name}_feature"
        base_dir = self.rl_results_dir
        base_path = f'{base_dir}/case_{case_id}'
        metadata_path = f'{base_path}/metadata_initial.pkl'
        action_path, action_name, action_epe = get_best_epe_action(base_path)
        # original_epe = get_origianl_epe(base_path)
        action = torch.load(action_path, map_location='cpu')
        metadata = pickle.load(open(metadata_path, 'rb'))
        # action_mask = get_action_mask(metadata)
        action_mask = metadata['action_mask']
        init_edge_params = vertices_to_edges(metadata['original_vertices'], metadata['polygon_ids'])
        original_measure_points = metadata['epe_points'].clone()
        opt_vertices, opt_measure_points = get_vertices_by_action(action, action_mask, metadata)
        opt_edge_params = vertices_to_edges(opt_vertices, metadata['polygon_ids'])

        save_dir = f'{save_dir}/{self.rltag}_{self.feature_tag}_{self.y_cond}/case_{case_id}'
        os.makedirs(save_dir, exist_ok=True)

        if save_img:
            img_save_dir = f'{save_dir}/images'
            os.makedirs(img_save_dir, exist_ok=True)
            initial_epe_name = f'{img_save_dir}/case{case_id}_initial_epe.png'
            visualize_measures_center_epe(init_edge_params, original_measure_points, metadata,  seg_name=initial_epe_name, vis_epe=True, show=False)
            opt_epe_name = f'{img_save_dir}/case{case_id}_opt_epe.png'
            visualize_measures_center_epe(opt_edge_params, opt_measure_points, metadata,  seg_name=opt_epe_name, vis_epe=True, show=False)


        case_info = {
            'image_shape': metadata['img_shape'],
            'epe_points': []
        }
        for mp_idx, mp in enumerate(original_measure_points):
            if 'C' in metadata['center_epe_types'][mp_idx]:
                start_point = init_edge_params[mp_idx][:, 0].int().tolist()
                end_point = init_edge_params[mp_idx][:, 1].int().tolist()
                original_mp = original_measure_points[mp_idx].int().tolist()
                mp_type = metadata['center_epe_types'][mp_idx]
                mp_next_type = metadata['center_epe_types'][mp_idx + 1] if mp_idx + 1 < len(metadata['center_epe_types']) else None
                opt_mp = opt_measure_points[mp_idx].int().tolist()
                opt_vel, opt_dist = opt_vel_dist(original_mp, opt_mp)
                print(f"case_id: {case_id}, mp_idx: {mp_idx}")
                print(f"original_mp: {original_mp}, opt_mp: {opt_mp}, opt_vel: {opt_vel}, opt_dist: {opt_dist}")
                K, D = opt_K_D(metadata['velocities'][mp_idx][:, 0].int().tolist(), opt_vel, opt_dist)
                mp_info = {
                    'case_id': case_id,
                    'epe_id': mp_idx,
                    'location': {
                        'start': start_point,
                        'end': end_point,
                        'original_mp': original_mp,
                        'mp_velocity': metadata['velocities'][mp_idx][:, 0].int().tolist(),
                    },
                    "features": self.find_llm_feature(case_id, mp_idx),
                    "result": {
                        "optimized_mp": opt_mp,
                        "opt_velocity": opt_vel,
                        "opt_distance": opt_dist,
                        "K": K,
                        "D": D,
                        "Y": opt_Y(K, D, self.y_cond),
                    }
                }
                print(f"mp_info: {mp_info}")
                print(f"llm feature: {mp_info['features']}")
                epe_type = metadata['center_epe_types'][mp_idx]
                # mp_info['features']['types'] = epe_type
                mp_info['features']['on_horizontal_edge'] = True if 'H' in epe_type else False
                mp_info['features']['on_vertical_edge'] = True if 'V' in epe_type else False
                mp_info['features']['on_start_corner_seg'] = start_corner_seg(mp_type, mp_next_type)
                mp_info['features']['on_end_corner_seg'] = end_corner_seg(mp_type, mp_next_type)
                case_info['epe_points'].append(mp_info)
        case_info = convert_to_standard_types(case_info)
        json_name = f'{save_dir}/case{case_id}_info.json'
        with open(json_name, 'w') as f:
            json.dump(case_info, f, indent=4)

if __name__ == '__main__':
#     base_dir =  '/Users/guojinc/intern/github/figures/ICCAD24DiffOPC/tmp/iccad13/diffopc-rl/dppo/results_0608_iccad13/outputs/'
#     for i in range(1, 11):
#         extract_features(base_dir, i, 'dppo')
#     for dataset_name in ['iccad13', 'nvdla']:
#         for c in ['3', '5', '7', '9']:
#             y_cond = f'{c}yeqkd'
#             print(f'Extracting features for {dataset_name} with {y_cond}')
#             fllm = FeatureByLLM(
#                 dataset_name=dataset_name,
#                 rl_results_dir=f'/Users/guojinc/intern/github/figures/ICCAD24DiffOPC/tmp/{dataset_name}/diffopc-rl/dppo/results_0608_{dataset_name}/outputs/',
#                 llm_results_dir=f'/Users/guojinc/intern/projects/opc_assistant/agents/feature_agent/{dataset_name}_json_dump',
#                 rltag='dppo',
#                 feature_tag='feature_by_llm',
#                 y_cond=y_cond,
#                 feature_save_dir="./benchmark/llm_bench"
#             )
#             fllm.extract_features()

    # on eda machine
    for dataset_name in ['iccad13', 'nvdla']:
        for c in ['3', '5', '7', '9']:
            y_cond = f'{c}yeqkd'
            print(f'Extracting features for {dataset_name} with {y_cond}')
            fllm = FeatureByLLM(
                dataset_name=dataset_name,
                rl_results_dir=f'./benchmark/rl_dump/{dataset_name}/diffopc-rl/dppo/results_0608_{dataset_name}/outputs/',
                llm_results_dir=f'./benchmark/llm_bench/{dataset_name}_json_dump',
                rltag='dppo',
                feature_tag='feature_by_llm',
                y_cond=y_cond,
                feature_save_dir="./benchmark/llm_bench"
            )
            fllm.extract_features()