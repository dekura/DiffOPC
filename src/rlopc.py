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
from src.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)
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

    eval_metrics = ["l2", "pvb", "epe", "shot", "runtime", "iter"]

    metric_dict = {}

    for m in eval_metrics:
        metric_dict["eval_" + m] = []

    for i in range(len(dataset)):
        data = dataset[i]
        target, edge_params, vertices_params, metadata, data_idx = data
        log.info(f"Evaluating data {data_idx} using consts: {cfg.opc.EPE_CHECK_CONSTS}")
        evaluater = Evaluater(target, litho, device, cfg.opc.EPE_CHECK_CONSTS)
        assert torch.equal(edge_params, vertices_to_edges(vertices_params, metadata["polygon_ids"])), "Edge params do not match vertices params"
        begin = time.time()
        env = hydra.utils.instantiate(cfg.rl.env,
                vertices=vertices_params, target=target,
                litho=litho, opc_model=opc_model, evaluater=evaluater, case_id=data_idx,
                metadata=metadata, device=device, aim_logger=logger[0])
        model = PPO("MlpPolicy", env, verbose=1, n_steps=cfg.rl.env.step_per_epoch)
        model.learn(total_timesteps=cfg.rl.total_rl_steps)
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            obs, reward, env_done, truncated, _ = env.step(action)
            done = env_done
            print(f"Reward: {reward:.4f}")
        runtime = time.time() - begin
        print(f"Runtime: {runtime:.4f}")
        torch.cuda.empty_cache()

    object_dict = {
        "cfg": cfg,
        "logger": logger,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)


    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="rlopc.yaml")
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
