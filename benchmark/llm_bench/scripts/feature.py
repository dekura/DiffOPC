"""
Author: Guojin Chen @ CUHK-CSE
Homepage: https://gjchen.me
Date: 2024-07-07 11:05:50
LastEditTime: 2024-07-07 18:10:45
Contact: cgjcuhk@gmail.com
Description: extract features from the RL results
"""
import os
import sys
import json
import torch
import pickle
import numpy as np
from shapely import Point, Polygon, LineString
sys.path.append('./')
from vis_common import get_best_epe_action, vertices_to_edges, get_vertices_by_action
from vis_common import merge_vertices, convert_to_standard_types

def tensor_to_standard_polygons(vertices, polygon_ids):
    total_polygons = torch.unique(polygon_ids).shape[0]
    polygons = []
    for polygon_id in range(total_polygons):
        polygon = vertices[polygon_ids ==  polygon_id].tolist()
        polygons.append(polygon)
    return polygons


def close_vel_dir_has_polygon(distances):
    if distances[0] < 80:
        return True
    return False

def far_vel_dir_has_polygon(distances):
    if distances[0] >= 80 and distances[0] <150:
        return True
    return False

def near_jog(mp_line_length):
    if mp_line_length < 30:
        return True
    return False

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




def extract_features(base_dir, case_id, tag, save_dir='./iccad13_feature', save_img=False):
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

    merged_vertices, merged_polygon_ids = merge_vertices(metadata['original_vertices'], metadata['polygon_ids'])
    standard_polygons = tensor_to_standard_polygons(merged_vertices, merged_polygon_ids)

    # print(merged_vertices)
    # print(standard_polygons)
    shapely_polygons_arr = [Polygon(polygon) for polygon in standard_polygons]


    save_dir = f'{save_dir}/{tag}/case_{case_id}'
    os.makedirs(save_dir, exist_ok=True)

    case_info = {
        'image_shape': metadata['img_shape'],
        'epe_points': []
    }
    case_stats = {
        'total_polygons': len(standard_polygons),
        'min_corner_seg': +float('inf'),
        'max_corner_seg': -float('inf'),
        'min_mp_to_poly_dist': +float('inf'),
        'max_mp_to_poly_dist': -float('inf'),
    }
    for mp_idx, mp in enumerate(original_measure_points):
        if 'C' in metadata['center_epe_types'][mp_idx]:
            start_point = init_edge_params[mp_idx][:, 0].int().tolist()
            end_point = init_edge_params[mp_idx][:, 1].int().tolist()
            mp_line = [start_point, end_point]
            mp_line = LineString(mp_line)
            mp_line_length = mp_line.length
            original_mp = original_measure_points[mp_idx].int().tolist()
            shapely_mp = Point(original_mp)
            mp_type = metadata['center_epe_types'][mp_idx]
            mp_next_type = metadata['center_epe_types'][mp_idx + 1] if mp_idx + 1 < len(metadata['center_epe_types']) else None
            # print(f"original_mp: {shapely_mp}")
            # print(f"mp_line: {mp_line}")
            # print(f"mp_line length: {mp_line.length}")
            if mp_line.length < case_stats['min_corner_seg']:
                case_stats['min_corner_seg'] = mp_line.length
            if mp_line.length > case_stats['max_corner_seg']:
                case_stats['max_corner_seg'] = mp_line.length
            distances = []
            for poly in shapely_polygons_arr:
                distance = poly.exterior.distance(shapely_mp)
                distances.append(distance)
            distances.sort()
            distances = [d for d in distances if d > 0]
            # print(f"distances: {distances}")
            if distances[0] < case_stats['min_mp_to_poly_dist']:
                case_stats['min_mp_to_poly_dist'] = distances[0]
            if distances[0] > case_stats['max_mp_to_poly_dist']:
                case_stats['max_mp_to_poly_dist'] = distances[0]

            opt_mp = opt_measure_points[mp_idx].int().tolist()
            mp_info = {
                'features': {
                    'start': start_point,
                    'end': end_point,
                    'original_mp': original_mp,
                    'mp_velocity': metadata['velocities'][mp_idx][:, 0].int().tolist(),
                    'types': metadata['center_epe_types'][mp_idx],
                    "close_vel_dir_has_polygon": close_vel_dir_has_polygon(distances),
                    "far_vel_dir_has_polygon": far_vel_dir_has_polygon(distances),
                    "near_jog": near_jog(mp_line_length),
                    "on_start_corner_seg": start_corner_seg(mp_type, mp_next_type),
                    "on_end_corner_seg": end_corner_seg(mp_type, mp_next_type),
                },
                "result": {
                    "optimized_mp": opt_mp,
                    "opt_velocity": metadata['velocities'][mp_idx][:, 0].int().tolist(),
                    "opt_distance": (np.array(opt_mp) - np.array(original_mp)).tolist()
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
    print(f"case_stats: {case_stats}")
    case_info = convert_to_standard_types(case_info)
    json_name = f'{save_dir}/case{case_id}_info.json'
    with open(json_name, 'w') as f:
        json.dump(case_info, f, indent=4)

if __name__ == '__main__':
    base_dir =  '/Users/guojinc/intern/github/figures/ICCAD24DiffOPC/tmp/iccad13/diffopc-rl/dppo/results_0608_iccad13/outputs/'
    extract_features(base_dir, 1, 'dppo')