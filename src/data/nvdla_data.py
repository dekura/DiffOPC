import torch
from torch.utils.data import Dataset

import src.data.loaders.glp_seg as glp_seg
from src.data.loaders.segments import SegmentsInitTorch
from src.opc.evaluation import get_epe_map


class NVDLADataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        tile_size_x: int,
        tile_size_y: int,
        offset_x: int,
        offset_y: int,
        seg_length: int,
        sraf_forbidden: int,
        start_idx: int,
        end_idx: int,
        down_scale: int,
        device: torch.device,
        EPE_CHECK_CONSTS: dict,
    ):
        self.data_dir = data_dir
        self.tile_size_x = tile_size_x
        self.tile_size_y = tile_size_y
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.seg_length = seg_length
        self.sraf_forbidden = sraf_forbidden
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.down_scale = down_scale
        self.device = device
        self.EPE_CHECK_CONSTS = EPE_CHECK_CONSTS

    def __len__(self):
        return self.end_idx - self.start_idx + 1

    def __getitem__(self, index):
        data_idx = index + self.start_idx
        assert data_idx <= self.end_idx, f"Index {index} out of bounds"
        glp_path = f"{self.data_dir}/M1_test{data_idx}.glp"
        design = glp_seg.Design(glp_path, down=self.down_scale)
        target, edge_params, vertices_params, metadata = SegmentsInitTorch().run(
            design,
            self.tile_size_x,
            self.tile_size_y,
            self.offset_x,
            self.offset_y,
            self.seg_length,
            self.sraf_forbidden,
            self.device,
        )
        # use the iccad 13 epe map
        _, iccad13_epe_samples, iccad13_epe_types = get_epe_map(target, self.EPE_CHECK_CONSTS)
        # swap x and y beacause the implementation is different
        iccad13_epe_samples = iccad13_epe_samples[:, [1, 0]]
        metadata["iccad13_epes"] = iccad13_epe_samples
        metadata["iccad13_epe_types"] = iccad13_epe_types
        return target, edge_params, vertices_params, metadata, data_idx


class NVDLASingle(Dataset):
    def __init__(
        self,
        data_dir: str,
        tile_size_x: int,
        tile_size_y: int,
        offset_x: int,
        offset_y: int,
        seg_length: int,
        sraf_forbidden: int,
        data_idx: int,
        down_scale: int,
        device: torch.device,
        EPE_CHECK_CONSTS: dict,
    ):
        self.data_dir = data_dir
        self.tile_size_x = tile_size_x
        self.tile_size_y = tile_size_y
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.seg_length = seg_length
        self.sraf_forbidden = sraf_forbidden
        self.data_idx = data_idx
        self.down_scale = down_scale
        self.device = device
        self.EPE_CHECK_CONSTS = EPE_CHECK_CONSTS

    def __len__(self):
        return 1

    def __getitem__(self, index):
        # assert index == 0, f"Index {index} out of bounds"
        data_idx = index + self.data_idx
        glp_path = f"{self.data_dir}/M1_test{data_idx}.glp"
        design = glp_seg.Design(glp_path, down=self.down_scale)
        target, edge_params, vertices_params, metadata = SegmentsInitTorch().run(
            design,
            self.tile_size_x,
            self.tile_size_y,
            self.offset_x,
            self.offset_y,
            self.seg_length,
            self.sraf_forbidden,
            self.device,
        )
        # use the iccad 13 epe map
        _, iccad13_epe_samples, iccad13_epe_types = get_epe_map(target, self.EPE_CHECK_CONSTS)
        # swap x and y beacause the implementation is different
        iccad13_epe_samples = iccad13_epe_samples[:, [1, 0]]
        metadata["iccad13_epes"] = iccad13_epe_samples
        metadata["iccad13_epe_types"] = iccad13_epe_types
        return target, edge_params, vertices_params, metadata, data_idx
