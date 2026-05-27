from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from torch_geometric.data import Data

from .features import compute_training_data, load_data_from_trajectory_db

BEST_CATBOOST_PARAMS: Dict[str, object] = {
    "depth": 7,
    "learning_rate": 0.012083751399057673,
    "iterations": 1600,
    "l2_leaf_reg": 0.013948651335659996,
    "subsample": 0.6785271156375882,
    "min_data_in_leaf": 20,
    "bootstrap_type": "Bernoulli",
}

_data_cache: Dict[str, List[Data]] = {}


def train_catboost(
    features: np.ndarray,
    gt_force_mae: np.ndarray,
    params: Optional[Dict[str, object]] = None,
    gpu_device: Optional[str] = None,
) -> Tuple:
    """Train a CatBoost regressor to predict GT force MAE from disagreement features.

    Returns:
        ``(model, metrics)`` where *model* is the fitted ``CatBoostRegressor``
        and *metrics* is a dict with training statistics.
    """
    from catboost import CatBoostRegressor

    if params is None:
        params = dict(BEST_CATBOOST_PARAMS)

    X = np.log1p(features)
    y = np.log1p(gt_force_mae.ravel())

    cb_params = dict(params)
    cb_params["loss_function"] = "RMSE"
    cb_params["random_seed"] = cb_params.pop("random_seed", 42)
    cb_params["verbose"] = cb_params.pop("verbose", 0)
    if gpu_device is not None:
        cb_params["task_type"] = "GPU"
        cb_params["devices"] = gpu_device

    model = CatBoostRegressor(**cb_params)
    model.fit(X, y)

    raw_pred_train = model.predict(X)
    pred_train = np.expm1(raw_pred_train)
    sp_train = float(spearmanr(pred_train, gt_force_mae.ravel()).statistic)

    metrics: Dict[str, object] = {
        "train_spearman": sp_train,
        "train_size": int(X.shape[0]),
    }

    return model, metrics


def evaluate_catboost(
    model,
    features: np.ndarray,
    gt_force_mae: np.ndarray,
) -> Dict[str, object]:
    """Evaluate a trained CatBoost model on a held-out set."""
    X = np.log1p(features)
    pred = np.expm1(model.predict(X))
    y = gt_force_mae.ravel()

    sp = float(spearmanr(pred, y).statistic)
    metrics: Dict[str, object] = {"spearman": sp, "size": int(X.shape[0])}

    hard_frac = 0.10
    hard_thr = float(np.quantile(y, 1.0 - hard_frac))
    hard_labels = (y >= hard_thr).astype(int)
    metrics["average_precision_hard"] = float(
        average_precision_score(hard_labels, pred)
    )
    return metrics


def retrain_catboost_oracle(
    surrogate_oracle,
    actor: torch.nn.Module,
    train_data: List[Data],
    catboost_params: Optional[Dict[str, object]] = None,
    batch_size: int = 64,
    eval_data: Optional[List[Data]] = None,
    gpu_device: Optional[str] = None,
    device: str = "cuda:0",
) -> Dict[str, object]:
    """Retrain the CatBoost model inside a ``CatBoostOracle``.

    Trains on *train_data* only, then evaluates the fitted model on
    *eval_data* to detect overfitting.

    Returns a metrics dict with train (and optionally eval) statistics.
    """
    features, gt_mae, _ = compute_training_data(
        train_data,
        actor,
        surrogate_oracle.model,
        device=device,
        batch_size=batch_size,
    )

    cb_model, metrics = train_catboost(
        features,
        gt_mae,
        params=catboost_params,
        gpu_device=gpu_device,
    )
    surrogate_oracle.catboost_model = cb_model

    if eval_data is not None:
        eval_features, eval_gt_mae, _ = compute_training_data(
            eval_data,
            actor,
            surrogate_oracle.model,
            device=device,
            batch_size=batch_size,
        )
        eval_metrics = evaluate_catboost(cb_model, eval_features, eval_gt_mae)
        metrics.update({f"eval_{k}": v for k, v in eval_metrics.items()})

    return metrics


def _get_cached(key: str, loader, *args, **kwargs) -> List[Data]:
    if key not in _data_cache:
        _data_cache[key] = loader(*args, **kwargs)
    return _data_cache[key]


def retrain_catboost_step(
    cfg: DictConfig,
    surrogate_oracle,
    actor: torch.nn.Module,
    train_dataset,
    iteration: int,
    logger,
    local_rank: int,
    world_size: int,
) -> None:
    """Full CatBoost retraining step called from the GOLF training loop.

    Handles trajectory DB caching, replay-buffer collection, config
    resolution, training, logging, and DDP barriers.
    """
    if local_rank == 0:
        print(f"[Iteration {iteration}] Training CatBoost on fresh features...")

    train_traj_data = _get_cached(
        "train", load_data_from_trajectory_db, cfg.catboost.train_trajectories_db
    )

    replay_states = []
    rb = train_dataset.replay_buffer
    for idx in range(rb.size):
        s = rb.states[idx]
        if s is not None:
            replay_states.append(s)

    all_data = train_traj_data + replay_states

    eval_data = None
    eval_db = cfg.catboost.get("eval_trajectories_db", None)
    if eval_db is not None:
        eval_max = cfg.catboost.get("eval_max_samples", None)
        eval_data = _get_cached(
            "eval", load_data_from_trajectory_db, eval_db, max_samples=eval_max
        )

    cb_params = OmegaConf.to_container(
        cfg.surrogate_oracle.get("catboost_params", {}), resolve=True
    )

    # Run both models on trajectories + replay-buffer states and, in the same
    # pass, collect per-molecule embeddings from the online model.  This avoids
    # a second forward pass over the replay buffer purely for diversity.
    features, gt_mae, all_embeddings = compute_training_data(
        all_data,
        actor,
        surrogate_oracle.model,
        device=f"cuda:{local_rank}",
        batch_size=cfg.catboost.batch_size,
        collect_embeddings=True,
    )

    cb_model, cb_metrics = train_catboost(
        features,
        gt_mae,
        params=cb_params if cb_params else None,
        gpu_device=cfg.catboost.get("gpu_device", None),
    )
    surrogate_oracle.catboost_model = cb_model

    # Optional evaluation on held-out trajectories DB (no embeddings needed).
    if eval_data is not None:
        eval_features, eval_gt_mae, _ = compute_training_data(
            eval_data,
            actor,
            surrogate_oracle.model,
            device=f"cuda:{local_rank}",
            batch_size=cfg.catboost.batch_size,
        )
        eval_metrics = evaluate_catboost(cb_model, eval_features, eval_gt_mae)
        cb_metrics.update({f"eval_{k}": v for k, v in eval_metrics.items()})

    if local_rank == 0:
        print(f"[Iteration {iteration}] CatBoost metrics: {cb_metrics}")
        if logger is not None:
            log_dict = {
                f"catboost/{k}": v
                for k, v in cb_metrics.items()
                if isinstance(v, (int, float))
            }
            log_dict["epoch"] = iteration * cfg.num_epochs_per_update
            logger.log(log_dict)

    # Compute and cache seed embeddings for diversity selection.
    # Diversity is active when catboost.diversity_pool_size (N) is set and is
    # strictly greater than num_training_episodes_per_update (M).
    diversity_pool_size = cfg.catboost.get("diversity_pool_size", None)
    diversity_enabled = (
        diversity_pool_size is not None
        and int(diversity_pool_size) > int(cfg.num_training_episodes_per_update)
    )

    if diversity_enabled:
        if all_embeddings is not None and all_embeddings.shape[0] > 0:
            # Main seed set: train trajectories + replay buffer.
            surrogate_oracle.seed_embeddings_train_rb = all_embeddings

            # Backward-compatible field: replay-only seed slice.
            if len(replay_states) > 0:
                offset = len(train_traj_data)
                n_replay = len(replay_states)
                end = offset + n_replay
                if end <= all_embeddings.shape[0]:
                    replay_embeddings = all_embeddings[offset:end]
                else:
                    if local_rank == 0:
                        print(
                            f"[Iteration {iteration}] Warning: embedding array shorter "
                            "than expected; disabling replay-only diversity embeddings"
                        )
                    replay_embeddings = None
            else:
                replay_embeddings = None
        else:
            surrogate_oracle.seed_embeddings_train_rb = None
            replay_embeddings = None
        surrogate_oracle.replay_embeddings = replay_embeddings

    if world_size > 1:
        dist.barrier()
