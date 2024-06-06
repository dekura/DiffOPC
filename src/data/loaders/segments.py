import sys

sys.path.append(".")
import math
import multiprocessing as mp

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as func
import torch.optim as optim

# import pycommon.utils as common
import src.data.loaders.glp_seg as glp_seg
from src.data.datatype import COMPLEXTYPE, REALTYPE
from src.litho.simple import LithoSim
from src.opc.utils import (
    right_perpendicular_unit_vector,
    segment_polygon_edges_with_labels,
)
from src.opc.evaluation import get_epe_map


class Initializer:
    def __init__(self):
        pass

    def run(self, design, sizeX, sizeY, offsetX, offsetY, device, dtype=REALTYPE):
        pass


def segs2metadata(seg_params, vertices, start_polygon_id, device):
    edge_params = []
    polygon_ids = []
    direction_vectors = []
    velocities = []
    corner_ids = []
    epe_points = []
    seg_types = []

    vertices_params = []
    vertices_fixed_list = []
    vertices_types = []

    for idx, poly in enumerate(seg_params):
        polygon_ids.append(torch.full((len(poly),), idx + start_polygon_id, dtype=torch.int32))
        is_clockwise = True if poly[0]["direction"][0] == 1 else False
        for seg in poly:
            edge_params.append(seg["segment"].detach().clone())
            direction_vectors.append(seg["direction"].detach().clone())
            # proceed to mark corners
            corner = 1 if "C" in seg["type"] else 0
            corner_ids.append(corner)
            # proceed to calculate the velocity
            velocity = right_perpendicular_unit_vector(seg["direction"])
            if not is_clockwise:
                velocity = -velocity
            velocity = torch.stack([velocity, velocity], dim=0)
            velocity = torch.transpose(velocity, 0, 1)
            velocities.append(velocity.round())
            epe_points.append(seg["epe_point"].detach().clone())
            seg_types.append(seg["type"])
    for idx, poly in enumerate(vertices):
        for vert in poly:
            vertices_params.append(vert["vertex"].detach().clone())
            vertices_fixed_list.append(vert["fixed"])
            vertices_types.append(vert["type"])
    edge_params = torch.stack(edge_params, dim=0).to(device).requires_grad_(True)
    polygon_ids = torch.cat(polygon_ids, dim=0).to(device)
    direction_vectors = torch.stack(direction_vectors, dim=0).to(device)
    velocities = torch.stack(velocities, dim=0).to(device)
    corner_ids = torch.tensor(corner_ids, dtype=torch.int32, device=device)
    epe_points = torch.stack(epe_points, dim=0).to(device)

    vertices_params = torch.stack(vertices_params, dim=0).to(device).requires_grad_(False)
    vertices_fixed_list = torch.tensor(vertices_fixed_list, dtype=torch.bool, device=device)
    return edge_params, polygon_ids, direction_vectors, velocities, corner_ids, epe_points, seg_types, vertices_params, vertices_fixed_list, vertices_types


class SegmentsInitTorch(Initializer):
    def __init__(self):
        super().__init__()

    def run(
        self,
        design,
        sizeX,
        sizeY,
        offsetX,
        offsetY,
        seg_length,
        sraf_forbidden,
        device,
        dtype=REALTYPE,
        start_segment_id=0,
        start_polygon_id=0,
    ):
        self.device = device
        design.center(sizeX, sizeY, offsetX, offsetY)
        target = torch.tensor(design.mat(sizeX, sizeY, offsetX, offsetY), dtype=dtype, device=device)
        target_edges = design.polygon_edges
        seg_params, vertices = segment_polygon_edges_with_labels(target_edges, seg_length, start_segment_id=start_segment_id)

        edge_params, polygon_ids, direction_vectors, velocities, corner_ids, center_epe_points, seg_types, vertices_params, vertices_fixed_list, vertices_types = segs2metadata(
            seg_params, vertices, start_polygon_id=start_polygon_id, device=self.device
        )
        shape = (sizeX, sizeY)
        assert polygon_ids.shape[0] == edge_params.shape[0]
        assert polygon_ids.shape[0] == direction_vectors.shape[0]
        assert edge_params.shape == velocities.shape
        assert edge_params.shape[0] == vertices_params.shape[0]

        # use the iccad 13 epe map
        _, iccad13_epe_samples, iccad13_epe_types = get_epe_map(target)
        # swap x and y beacause the implementation is different
        iccad13_epe_samples = iccad13_epe_samples[:, [1, 0]]
        metadata = {
            "img_shape": shape,
            "polygon_ids": polygon_ids,
            "direction_vectors": direction_vectors,
            "velocities": velocities,
            "corner_ids": corner_ids,
            "sraf_forbidden": sraf_forbidden,
            "epe_points": iccad13_epe_samples,
            "epe_types": iccad13_epe_types,
            "seg_types": seg_types,
            "vertices_fixed_list": vertices_fixed_list,
            "vertices_types": vertices_types,
        }
        metadata["iccad13_epes"] = iccad13_epe_samples
        metadata["iccad13_epe_types"] = iccad13_epe_types
        metadata["center_epe_points"] = center_epe_points
        metadata["center_epe_types"] = seg_types
        return target, edge_params, vertices_params, metadata


if __name__ == "__main__":
    import levelset as ilt

    maskfile = "./benchmark/edge_bench/edge_test1.glp"
    mask_shape = (512, 512)
    mref = glp_seg.Design(maskfile, down=1)
