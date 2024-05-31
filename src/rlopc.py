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

import src.opc.evaluation as evaluation
from src.litho.simple import LithoSim
from src.opc.edgeilt import EdgeILTCfg, EdgeILTSolver
from src.opc.utils import vertices_to_edges
from src.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)
from src.rl.dppo import PolygonEnv
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure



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

    # log.info(f"Instantiating logger <{cfg.logger.aim._target_}>")
    # aim_logger = hydra.utils.instantiate(cfg.logger.aim)

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    eval_metrics = ["l2", "pvb", "epe", "shot", "runtime", "iter"]

    metric_dict = {}

    for m in eval_metrics:
        metric_dict["eval_" + m] = []

    # for _, data in enumerate(data_loader):
    for i in range(len(dataset)):
        data = dataset[i]
        target, edge_params, vertices_params, metadata, data_idx = data
        begin = time.time()
        # print(f"edge_params: {edge_params.shape}, vertices_params: {vertices_params.shape}")
        # print(f"vertices_params: {vertices_params}")
        # print(f"edge_params: {edge_params}")
        # print(f"edge_params from vertex_params: {vertices_to_edges(vertices_params, metadata['polygon_ids'])}")
        # print(f"seg_types: {metadata['seg_types']}")
        assert torch.equal(edge_params, vertices_to_edges(vertices_params, metadata["polygon_ids"])), "Edge params do not match vertices params"
        total_rl_steps = 2000
        step_per_epoch = 5
        max_action = 20
        env = PolygonEnv(
            vertices_params,
            metadata["vertices_fixed_list"],
            metadata["vertices_types"],
            max_action,
            step_per_epoch,
            target,
            litho,
            opc_model,
            data_idx,
            metadata,
            device=device,
            aim_logger=logger[0]
        )
        model = PPO("MlpPolicy", env, verbose=1, n_steps=step_per_epoch)
        model.learn(total_timesteps=total_rl_steps)
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            obs, reward, env_done, truncated, _ = env.step(action)
            done = env_done
            print(f"Reward: {reward:.4f}")
        runtime = time.time() - begin
        print(f"Runtime: {runtime:.4f}")
        # if cfg.get("eval"):
        #     l2, pvb, epe, shot = evaluation.evaluate(best_mask, target, litho, device=device, scale=1, shots=cfg.opc.eval_shot)
        #     metric_dict["eval_l2"].append(l2)
        #     metric_dict["eval_pvb"].append(pvb)
        #     metric_dict["eval_epe"].append(epe)
        #     metric_dict["eval_shot"].append(shot)
        #     metric_dict["eval_runtime"].append(runtime)
        #     metric_dict["eval_iter"].append(best_mask_iter)
        #     log.info(
        #         f"[Testcase {data_idx}]: L2 {l2:.0f}; PVBand {pvb:.0f}; EPE {epe:.0f}; Shot: {shot:.0f}; BestIter: {best_mask_iter} SolveTime: {runtime:.2f}s"
        #     )

    object_dict = {
        "cfg": cfg,
        "logger": logger,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    # log_info = ""
    # for m in eval_metrics:
    #     if len(metric_dict["eval_" + m]) > 0:
    #         metric_dict[m] = sum(metric_dict["eval_" + m]) / len(metric_dict["eval_" + m])
    #         log_info += f"avg_{m}: {metric_dict[m]:.1f}; "
    #         logger[0].track(metric_dict[m], name=f"{m}")
    # log.info(log_info)

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="diffopc.yaml")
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
