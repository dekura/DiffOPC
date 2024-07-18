import time
from logging import Logger
from typing import Any, Dict, List, Optional, Tuple


import hydra
import rootutils
import torch
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #

from torch.utils.data import Dataset

from src.litho.simple import LithoSim
from src.opc.edgeilt import EdgeILTCfg, EdgeILTSolver
from src.opc.utils import vertices_to_edges
from src.opc.evaluation import Evaluater
import src.opc.evaluation as evaluation
from src.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
    pass_k,
)
from src.llm.tree_model import TreeBuilder
from stable_baselines3 import PPO


log = RankedLogger(__name__)


@task_wrapper
def solve(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple with metrics and dict with all instantiated objects.
    """

    log.info("Setting device")
    print(f"cfg.solver.device_id: {cfg.solver.device_id}")
    device = torch.device(f"cuda:{cfg.solver.device_id}" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    log.info(f"Instantiating litho module <{cfg.litho._target_}>")
    litho: LithoSim = hydra.utils.instantiate(cfg.litho, device=device)

    log.info("Instantiating OPC model")
    opc_model: EdgeILTSolver = EdgeILTSolver(EdgeILTCfg(cfg.opc), litho, device)

    log.info(f"Instantiating dataset <{cfg.data._target_}>")
    dataset: Dataset = hydra.utils.instantiate(cfg.data, device=device)

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Building tree model <{cfg.llm._target_}>")
    tree: TreeBuilder = hydra.utils.instantiate(cfg.llm)

    eval_metrics = ["l2", "pvb", "iccad_epe", "shot", "runtime", "iter", "epe_D", "Dgt1", "Dgt15", "precision", "recall", "f1-score", "support"]
    metric_dict = {}

    for m in eval_metrics:
        metric_dict["eval_" + m] = []

    log.info(f"Evaluating using consts: {cfg.opc.EPE_CHECK_CONSTS}")
    for i in range(len(dataset)):
        data = dataset[i]
        target, edge_params, vertices_params, metadata, data_idx = data
        evaluater = Evaluater(target, litho, device, cfg.opc.EPE_CHECK_CONSTS)
        assert torch.equal(edge_params, vertices_to_edges(vertices_params, metadata["polygon_ids"])), "Edge params do not match vertices params"
        opt_edge_params = tree.get_case_opt_edge_params(data_idx)
        edge_params = opt_edge_params.to(device)
        begin = time.time()
        case_df, case_report = tree.test_by_case(data_idx)
        report_dict = case_report.loc['weighted avg'].to_dict()
        report_info = f"[Testcase {data_idx}]:"
        for k, v in report_dict.items():
            metric_dict["eval_" + k].append(v)
            report_info += f" {k}: {v:.2f};"
        log.info(report_info)
        llm_epe_points = metadata['center_epe_points'].detach().clone()
        for index, row in case_df.iterrows():
            pred_Y = row['Y_DecisionTree_pred']
            mp_velocity = row['mp_velocity']
            epe_id = row['epe_id']
            opt_distance = torch.tensor(mp_velocity, device=device) * tree.revertY2dis(pred_Y)
            llm_epe_points[epe_id] = metadata['center_epe_points'][epe_id] + opt_distance
        metadata['llm_epe_points'] = llm_epe_points
        metadata['epe_points'] = llm_epe_points.clone().detach()
        _, _, _, _, _, best_mask, best_mask_iter  =  opc_model.solve(target, edge_params, metadata, case_id=data_idx)
        runtime = time.time() - begin
        l2, pvb, epe, shot = evaluation.evaluate(best_mask, target, litho, device=device, check_consts=cfg.opc.EPE_CHECK_CONSTS, scale=1, shots=False)
        metric_dict["eval_l2"].append(l2)
        metric_dict["eval_pvb"].append(pvb)
        metric_dict["eval_iccad_epe"].append(epe)
        metric_dict["eval_shot"].append(shot)
        metric_dict["eval_runtime"].append(runtime)
        metric_dict["eval_iter"].append(best_mask_iter)
        log.info(
            f"[Testcase {data_idx}]: L2 {l2:.0f}; PVBand {pvb:.0f}; ICCAD EPE {epe:.0f}; Shot: {shot:.0f}; BestIter: {best_mask_iter} SolveTime: {runtime:.2f}s")
        eva_l2, eva_pvb, eva_epe, epe_list = evaluater.run(best_mask)
        log.info(f"[my case{data_idx}]: Eva L2: {eva_l2:.0f}; Eva PVB: {eva_pvb:.0f}; Eva EPE: {eva_epe}; pass@1: {pass_k(epe_list, 1)}; pass@15: {pass_k(epe_list, 15)};")
        metric_dict["eval_epe_D"].append(eva_epe)
        metric_dict["eval_Dgt1"].append(pass_k(epe_list, 1))
        metric_dict["eval_Dgt15"].append(pass_k(epe_list, 15))
        torch.cuda.empty_cache()

    object_dict = {
        "cfg": cfg,
        "logger": logger,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    log_info = ""
    for m in eval_metrics:
        if len(metric_dict["eval_" + m]) > 0:
            metric_dict[m] = sum(metric_dict["eval_" + m]) / len(metric_dict["eval_" + m])
            log_info += f"avg_{m}: {metric_dict[m]:.2f}; "
            logger[0].track(metric_dict[m], name=f"{m}")
    log.info(log_info)

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="llm_opc.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for DiffOPC.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    # train the model
    metric_dict, _ = solve(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
