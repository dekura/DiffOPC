import os
import sys
import json
import torch
import pickle
from omegaconf import OmegaConf, ListConfig
sys.path.append('./')
from vis_common import get_best_epe_action, vertices_to_edges, get_vertices_by_action
from vis_common import visualize_measures_center_epe, merge_vertices, convert_to_standard_types

def build_dppo_epe(base_dir, case_id, tag, save_img=False):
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


    save_dir = f'./iccad13/{tag}/case_{case_id}'
    os.makedirs(save_dir, exist_ok=True)

    if save_img:
        img_save_dir = f'{save_dir}/images'
        initial_epe_name = f'{img_save_dir}/case{case_id}_initial_epe.png'
        visualize_measures_center_epe(init_edge_params, original_measure_points, metadata,  seg_name=initial_epe_name, vis_epe=True, show=False)
        opt_epe_name = f'{img_save_dir}/case{case_id}_opt_epe.png'
        visualize_measures_center_epe(opt_edge_params, opt_measure_points, metadata,  seg_name=opt_epe_name, vis_epe=True, show=False)

    json_name = f'{save_dir}/case{case_id}_info.json'
    case_info = {
        'image_shape': metadata['img_shape'],
        'epe_points': []
    }
    w, h = metadata['img_shape']
    for mp_idx, mp in enumerate(original_measure_points):
        if 'C' in metadata['center_epe_types'][mp_idx]:
            start_point = init_edge_params[mp_idx][:, 0].int().tolist()
            end_point = init_edge_params[mp_idx][:, 1].int().tolist()
            original_mp = original_measure_points[mp_idx].int().tolist()
            opt_mp = opt_measure_points[mp_idx].int().tolist()
            mp_info = {
                'features': {
                    'start': start_point,
                    'end': end_point,
                    'original_mp': original_mp,
                    'mp_velocity': metadata['velocities'][mp_idx][:, 0].int().tolist(),
                    'types': metadata['center_epe_types'][mp_idx]
                },
                'result': {
                    'optimized_mp': opt_mp,
                }
            }
            # print(f"image shape : {metadata['img_shape']}")
            # print(f"mp_idx: {mp_idx}, original edge params: {init_edge_params[mp_idx]}")
            # print(f"mp_idx: {mp_idx}, original mp: {original_measure_points[mp_idx]}")
            # print(f"mp_idx: {mp_idx}, optimized mp: {opt_measure_points[mp_idx]}")
            # print(f"velocity: {metadata['velocities'][mp_idx][:, 0]}")
            # print(f"types: {metadata['center_epe_types'][mp_idx]}")
            # print(f"mp_info: {mp_info}\n")
            case_info['epe_points'].append(mp_info)
    # print(f"case_info: {case_info}")

    merged_vertices, merged_polygon_ids = merge_vertices(metadata['original_vertices'], metadata['polygon_ids'])
    merged_edge_params = vertices_to_edges(merged_vertices, merged_polygon_ids)


    prompt = """You are an AI Optical Proximity Correction (OPC) expert. You are performing the EPE measurement retargeting task.
You are given a polygon layout and a set of measure points.
The measure points are originally placed on the edges of the polygons.
After optimization, the measure points are moved to new locations.
I will give you the original and optimized measure points, edge start and end points, edge type, and the velocity of the measure points.
Pretend you do not have the optimized measure points, and you need to determine the optimized measure points based on the given information, like position, edge type, velocity and the geometry information based on coordinates.
Based on the given information, please write a function that takes the original measurement points and other conditions as input features and give the printed optimized measurement points.
You can start from a simple rule-based method and gradually move to a more complex model.

Write a loss function to measure the difference between your predicted optimized measure and the golden optimized measure points.

The data is given in json format
{
    "image_shape": [width, height],
    "epe_points": [
        {
            "features": {
                "start": [x, y], # the start point of the edge
                "end": [x, y],   # the end point of the edge
                "original_mp": [x, y], # the original measure point
                "optimized_mp": [x, y], # the optimized measure point
                "mp_velocity": [x, y], # the velocity of the measure point
                "types": "C" # the type of the edge, CH: corner horizontal, CV: corner vertical, C: center
            },
            "result": {
                "optimized_mp": [x, y] # the optimized measure point
            }
        ...
    ]
}
"""
    total_polygons = torch.unique(metadata['polygon_ids']).shape[0]
    prompt += f"""This is a layout pattern case with {total_polygons} polygons. Each point is  [x, y]
"""
    for idx in torch.unique(merged_polygon_ids):
        prompt += f'''Polygon {idx} has {torch.sum(merged_polygon_ids == idx)} vertices: {merged_vertices[merged_polygon_ids == idx].int().tolist()}.
'''
    # case_info = OmegaConf.to_container(case_info, resolve=True)

    # case_info['prompt'] = prompt
    case_prompt = {
        'prompt': prompt
    }
    case_info = convert_to_standard_types(case_info)
    case_prompt = convert_to_standard_types(case_prompt)
    print(f"case_info: {case_info}")
    print(f"case_prompt: {case_prompt}")
    # print(prompt)
    with open(json_name, 'w') as f:
        json.dump(case_info, f)
    with open(json_name.replace('info', 'prompt'), 'w') as f:
        json.dump(case_prompt, f)






if __name__ == "__main__":
    # base_dir = '/Users/guojinc/intern/projects/opc_assistant/benchmark/iccad13/'
    base_dir =  '/Users/guojinc/intern/github/figures/ICCAD24DiffOPC/tmp/iccad13/diffopc-rl/dppo/results_0608_iccad13/outputs/'
    build_dppo_epe(base_dir, 4, "dppo")