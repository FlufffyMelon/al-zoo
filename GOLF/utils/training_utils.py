import datetime
import inspect
import os
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

JOB_TYPES = ["train_baseline", "evaluate", "GOLF", "GOLF_integrated"]


def validate_uncertainty_config(cfg: DictConfig) -> None:
    """Validate uncertainty settings for single-feature neural oracle configs."""
    surrogate_cfg = cfg.get("surrogate_oracle", {})
    surrogate_target = surrogate_cfg.get("_target_", "")

    if "SingleFeatureOracle" in surrogate_target:
        feature_name = surrogate_cfg.get("feature_name")
        if not feature_name:
            raise ValueError(
                "surrogate_oracle.feature_name must be set for SingleFeatureOracle."
            )
        print(f"[Config validation] feature_name: {feature_name}")
        return


def ignore_extra_args(foo):
    def indifferent_foo(**kwargs):
        signature = inspect.signature(foo)
        expected_keys = [
            p.name
            for p in signature.parameters.values()
            if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        ]
        filtered_kwargs = {k: kwargs[k] for k in kwargs if k in expected_keys}
        return foo(**filtered_kwargs)

    return indifferent_foo


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.use_deterministic_algorithms(True)  # throws if a non-deterministic op is hit
    # os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # CUDA ≥11, for matmuls
    os.environ["PYTHONHASHSEED"] = str(seed)
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = True

    # torch.set_num_threads(1)  # minimise CPU reduction race conditions
    # torch.set_num_interop_threads(1)


def create_exp_folder(cfg) -> Path:
    current_time = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    seed_str = f"_{cfg.seed}" if "seed" in cfg and cfg.seed is not None else ""
    exp_folder = os.path.join(cfg.log_dir, f"{cfg.exp_name}_{current_time}{seed_str}")

    return exp_folder


def check_cfg_parameters(cfg: DictConfig):
    if cfg.job_type not in JOB_TYPES:
        raise ValueError(f"job_type must be one of {JOB_TYPES}, got {cfg.job_type}")
    if cfg.job_type != "evaluate":
        if cfg.get("load_trainer", None):
            checkpoint_path = f"{cfg.load_trainer}_nnp"
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
            optimizer_path = f"{cfg.load_trainer}_optimizer"
            if not os.path.exists(optimizer_path):
                raise FileNotFoundError(f"Optimizer not found at {optimizer_path}")
            lr_scheduler_path = f"{cfg.load_trainer}_lr_scheduler"
            if not os.path.exists(lr_scheduler_path):
                raise FileNotFoundError(
                    f"LR scheduler not found at {lr_scheduler_path}"
                )
    # Validate uncertainty config for GOLF / GOLF_integrated job with NeuralOracle
    if cfg.job_type in ("GOLF", "GOLF_integrated"):
        surrogate_target = cfg.get("surrogate_oracle", {}).get("_target_", "")
        if (
            "SingleFeatureOracle" in surrogate_target
            or "CatBoostOracle" in surrogate_target
        ):
            validate_uncertainty_config(cfg)
    if cfg.job_type == "evaluate":
        if not cfg.resume:
            assert not Path(cfg.results_db_path).exists(), (
                f"Database file {cfg.results_db_path} exists!"
            )
            assert not Path(cfg.evaluation_metrics_path).exists(), (
                f"Evaluation metrics file {cfg.evaluation_metrics_path} exists!"
            )
        if cfg.evaluate_initial_conformations:
            assert (
                len(cfg.eval_early_stop_steps) == 1
                and cfg.eval_early_stop_steps[0] == 0
            )


def load_checkpoint_with_remapping(
    model, checkpoint_path, map_location=None, verbose=True
):
    """
    Load a model checkpoint by removing the 'nnp.' prefix from checkpoint keys.

    Specifically designed to handle the case where:
    1) The checkpoint has keys starting with "nnp.*"
    2) The model has matching keys but without the "nnp." prefix

    Args:
        model: The PyTorch model to load weights into
        checkpoint_path: Path to the checkpoint file
        verbose: Whether to print detailed logs about the loading process

    Returns:
        model: The model with loaded weights
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=map_location)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    if verbose:
        print(f"Loaded checkpoint from {checkpoint_path}")

    # Get current model state dict structure
    model_state = model.state_dict()

    # Create a new state dict with 'nnp.' prefix removed
    new_state_dict = {}
    missing_keys = []

    # print('model_state', model_state.keys())
    # print('state_dict', state_dict.keys())

    for target_key in model_state.keys():
        checkpoint_key_1 = f"nnp.{target_key}"
        checkpoint_key_2 = f"module.nnp.{target_key}"
        if checkpoint_key_1 in state_dict:
            new_state_dict[target_key] = state_dict[checkpoint_key_1]
        elif checkpoint_key_2 in state_dict:
            new_state_dict[target_key] = state_dict[checkpoint_key_2]
        else:
            missing_keys.append(target_key)

    # Report results
    if verbose:
        if missing_keys:
            print(f"Warning: {len(missing_keys)} keys were not found in checkpoint")
            if len(missing_keys) < 10:
                print(f"Missing keys: {missing_keys}")
            else:
                print(f"First few missing keys: {missing_keys[:5]}")

        if checkpoint_key_1 in state_dict:
            print(
                f"Remapped {len(new_state_dict)}/{len(model_state)} keys by removing 'nnp.' prefix"
            )
        elif checkpoint_key_2 in state_dict:
            print(
                f"Remapped {len(new_state_dict)}/{len(model_state)} keys by removing 'module.nnp.' prefix"
            )

    # Load the mapped state dict
    model.load_state_dict(new_state_dict, strict=False)

    return model
