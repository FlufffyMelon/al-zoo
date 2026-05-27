import datetime
import os
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.distributed as dist
import wandb
import redis
import json
from GOLF.data import collect_new_conformations
from GOLF.uncertainty import run_threshold_calibration, NeuralOracle, CatBoostOracle
from GOLF.uncertainty.catboost.training import retrain_catboost_step
from GOLF.uncertainty.diversity_selection import DiversitySelector
from GOLF.evaluate import evaluate_during_training
from GOLF.utils import recollate_batch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch_geometric.utils import scatter
from tqdm import tqdm

from .train import _remap_metric_keys, save_checkpoint, update_model
from .utils import (
    ConformationOptimizationStats,
    StepStats,
    create_exp_folder,
    get_atomization_energy,
    log_conformation_optimization_stats,
    read_metrics,
    reserve_db_ids,
    update_data_in_db,
    write_to_db,
)
from distributed_dft.golf_client import add_task, get_result


def train_baseline(cfg: DictConfig):
    # Check the configuration parameters
    experiment_folder = create_exp_folder(cfg)
    # Initialize the distributed environment
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # Initialize dataloaders
    train_dataset = instantiate(cfg.data.train_dataset)
    train_sampler = instantiate(
        cfg.data.train_distributed_sampler, dataset=train_dataset
    )
    train_dataloader = instantiate(
        cfg.data.train_dataloader, dataset=train_dataset, sampler=train_sampler
    )
    eval_dataset = instantiate(cfg.data.eval_dataset)
    eval_sampler = instantiate(cfg.data.eval_distributed_sampler, dataset=eval_dataset)
    eval_dataloader = instantiate(
        cfg.data.eval_dataloader, dataset=eval_dataset, sampler=eval_sampler
    )

    # Initialize NNP
    actor = instantiate(cfg.actor)
    if cfg.get("load_baseline", None):
        actor.load(cfg.load_baseline, remap=cfg.remap)
    elif cfg.get("load_trainer", None):
        actor.load(f"{cfg.load_trainer}_nnp", remap=cfg.remap)
    actor.train()

    # Initialize logger (only on rank 0)
    if local_rank == 0:
        logger = instantiate(cfg.logger, experiment_folder=experiment_folder)
        wandb.config.update(
            OmegaConf.to_container(cfg, resolve=True), allow_val_change=True
        )
        wandb.watch(actor)
    else:
        logger = None
    dist.barrier()

    # Initialize trainer
    num_train_batches = len(train_dataloader)
    trainer = instantiate(
        cfg.trainer,
        nnp=actor,
        onecycle_steps_per_epoch=num_train_batches,
        onecycle_epochs=cfg.max_epochs_num,
    )
    if cfg.get("load_trainer", None):
        trainer.load(cfg.load_trainer)

    for iteration in range(1, cfg.max_epochs_num + 1):
        update_model(
            trainer,
            train_dataloader,
            eval_dataloader,
            logger,
            iteration,
            surrogate_oracle=None,
            num_epochs=1,
            max_epochs=cfg.max_epochs_num,
        )
        dist.barrier()

        # Save checkpoints at specified frequency
        if local_rank == 0:
            if iteration % cfg.full_checkpoint_freq == 0:
                save_checkpoint(
                    experiment_folder,
                    iteration,
                    trainer,
                    dataset=None,
                    neural_oracle=None,
                    light_save=False,
                )

            # Save light checkpoint at specified frequency
            if iteration % cfg.light_checkpoint_freq == 0:
                save_checkpoint(
                    experiment_folder,
                    iteration,
                    trainer,
                    dataset=None,
                    neural_oracle=None,
                    light_save=True,
                )
        dist.barrier()

    # Save the final model
    if local_rank == 0:
        save_checkpoint(
            experiment_folder,
            iteration,
            trainer,
            dataset=None,
            neural_oracle=None,
            light_save=False,
        )


def train_GOLF(cfg: DictConfig):
    experiment_folder = create_exp_folder(cfg)
    # Extend NCCL heartbeat timeout so the watchdog does not abort the process
    # during the long collection loop (no NCCL collectives for ~several minutes).
    os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "7200")
    # Initialize the distributed environment
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=7200))
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)

    # Initialize dataloader
    train_dataset = instantiate(cfg.data.train_dataset)
    train_dataloader = instantiate(cfg.data.train_dataloader, dataset=train_dataset)
    eval_dataset = instantiate(cfg.data.eval_dataset)
    eval_sampler = instantiate(cfg.data.eval_distributed_sampler, dataset=eval_dataset)
    eval_dataloader = instantiate(
        cfg.data.eval_dataloader, dataset=eval_dataset, sampler=eval_sampler
    )

    # Initialize NNP
    actor = instantiate(cfg.actor)
    if cfg.get("load_baseline", None):
        actor.load(cfg.load_baseline, remap=cfg.remap_baseline)
    elif cfg.get("load_trainer", None):
        actor.load(f"{cfg.load_trainer}_nnp", remap=cfg.remap_baseline)
    actor.train()

    # TMP! Count and print the number of trainable parameters
    total_params = sum(p.numel() for p in actor.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")

    # Initialize logger (rank 0), envs and policy on all ranks
    if local_rank == 0:
        logger = instantiate(cfg.logger, experiment_folder=experiment_folder)
        wandb.config.update(
            OmegaConf.to_container(cfg, resolve=True), allow_val_change=True
        )
        wandb.watch(actor)
    else:
        logger = None

    surrogate_oracle = instantiate(cfg.surrogate_oracle, model=actor)

    if cfg.genuine_oracle.get("train_genuine_oracle", None) and cfg.genuine_oracle.get(
        "eval_genuine_oracle", None
    ):
        train_genuine_oracle = instantiate(cfg.genuine_oracle.train_genuine_oracle)
        eval_genuine_oracle = instantiate(cfg.genuine_oracle.eval_genuine_oracle)
    else:
        train_genuine_oracle = instantiate(cfg.genuine_oracle)
        eval_genuine_oracle = train_genuine_oracle

    env = instantiate(
        cfg.wrapper.env, world_size=dist.get_world_size(), rank=local_rank
    )
    # Make eval_env single-rank (no parallel behavior) regardless of DDP world size
    eval_env = instantiate(cfg.wrapper.eval_env, world_size=1, rank=0)

    policy = instantiate(cfg.policy.policy)
    eval_policy = instantiate(cfg.policy.eval_policy)

    # Initialize trainer
    num_train_batches = len(train_dataloader)
    trainer = instantiate(
        cfg.trainer,
        nnp=actor,
        onecycle_steps_per_epoch=num_train_batches,
        onecycle_epochs=cfg.max_epochs_num,
        resettable_steps_per_cycle=cfg.num_epochs_per_update * num_train_batches,
    )
    if cfg.load_trainer:
        trainer.load(cfg.load_trainer)

    # Number of iterations to run
    num_iterations = cfg.max_epochs_num // cfg.num_epochs_per_update

    for iteration in range(num_iterations):
        if world_size > 1:
            dist.barrier()

        # --- Check stop condition and broadcast to ALL ranks so every rank breaks
        # together.  Previously only rank 0 called `break`, which left the other
        # ranks hanging at the next barrier (deadlock → NCCL timeout → SIGABRT).
        should_stop = torch.zeros(1, dtype=torch.long, device=f"cuda:{local_rank}")
        if local_rank == 0:
            epochs_completed = iteration * cfg.num_epochs_per_update
            if train_dataset.buffer_full:
                print(
                    f"Training stopped - reached maximum oracle calls after {epochs_completed} epochs"
                )
                should_stop[0] = 1
        if world_size > 1:
            dist.broadcast(should_stop, src=0)
        if should_stop.item() == 1:
            break

        if local_rank == 0:
            epochs_completed = iteration * cfg.num_epochs_per_update
            # Evaluate NNP at first iteration and at specified frequency
            if iteration % cfg.eval_freq == 0:
                step_metrics = {
                    "Total_training_steps": trainer.total_it,
                    "epoch": iteration * cfg.num_epochs_per_update,
                }
                step_metrics.update(
                    evaluate_during_training(
                        policy=eval_policy,
                        actor=actor,
                        env=eval_env,
                        surrogate_oracle=surrogate_oracle,
                        genuine_oracle=eval_genuine_oracle,
                    )
                )
                logger.log(step_metrics, eval=True)
                logger.print_stats(step_metrics)

        # Ensure all ranks wait for evaluation before proceeding to collection
        if world_size > 1:
            dist.barrier()

        if isinstance(surrogate_oracle, CatBoostOracle):
            retrain_catboost_step(
                cfg=cfg,
                surrogate_oracle=surrogate_oracle,
                actor=actor,
                train_dataset=train_dataset,
                iteration=iteration,
                logger=logger,
                local_rank=local_rank,
                world_size=world_size,
            )

        run_threshold_calibration(
            cfg=cfg,
            iteration=iteration,
            policy=policy,
            actor=actor,
            surrogate_oracle=surrogate_oracle,
            env=env,
            logger=logger,
            local_rank=local_rank,
            world_size=world_size,
        )

        # --- Optionally wrap genuine oracle with diversity selection ---
        # Diversity is active when catboost.diversity_pool_size (N) is set and
        # is strictly greater than num_training_episodes_per_update (M).
        diversity_pool_size = cfg.catboost.get("diversity_pool_size", None)
        diversity_select_size = int(cfg.num_training_episodes_per_update)  # M
        diversity_enabled = (
            isinstance(surrogate_oracle, CatBoostOracle)
            and diversity_pool_size is not None
            and int(diversity_pool_size) > diversity_select_size
        )

        if diversity_enabled:
            active_genuine_oracle = DiversitySelector(
                genuine_oracle=train_genuine_oracle,
                actor=actor,
                pool_size=int(diversity_pool_size),
                select_size=diversity_select_size,
                replay_embeddings=getattr(
                    surrogate_oracle,
                    "seed_embeddings_train_rb",
                    getattr(surrogate_oracle, "replay_embeddings", None),
                ),
                device=f"cuda:{local_rank}",
                embed_batch_size=cfg.get("batch_size", 64),
                rank=local_rank,
                world_size=world_size,
            )
            if local_rank == 0:
                print(
                    f"[Iteration {iteration}] Diversity selection enabled: "
                    f"topN={diversity_pool_size}, finalM={diversity_select_size} "
                    f"(uncertainty->FPS, seed=train+rb)"
                )
        else:
            active_genuine_oracle = train_genuine_oracle

        # Collect experience on all ranks
        if local_rank == 0:
            print(f"[Iteration {iteration}] Collecting new conformations...")
        local_new_conformations, local_converged_or_TL, _ = collect_new_conformations(
            env=env,
            policy=policy,
            actor=actor,
            surrogate_oracle=surrogate_oracle,
            genuine_oracle=active_genuine_oracle,
            logger=logger,
        )

        # Gather counts for logging and control
        local_count_tensor = torch.tensor(
            [len(local_new_conformations)],
            device=f"cuda:{local_rank}",
            dtype=torch.long,
        )
        total_count_tensor = local_count_tensor.clone()
        if world_size > 1:
            dist.all_reduce(total_count_tensor, op=dist.ReduceOp.SUM)

        # Also gather converged/TL counts across ranks
        local_converged_tensor = torch.tensor(
            [local_converged_or_TL], device=f"cuda:{local_rank}", dtype=torch.long
        )
        total_converged_tensor = local_converged_tensor.clone()
        if world_size > 1:
            dist.all_reduce(total_converged_tensor, op=dist.ReduceOp.SUM)

        # Gather average distance metric from all DiversitySelector ranks
        if diversity_enabled:
            local_dist = getattr(active_genuine_oracle, "last_avg_dist_to_replay", None)
            local_dist_val = local_dist if local_dist is not None else 0.0
            local_dist_valid = 1 if local_dist is not None else 0
            dist_tensor = torch.tensor(
                [local_dist_val, local_dist_valid],
                device=f"cuda:{local_rank}",
                dtype=torch.float64,
            )
            if world_size > 1:
                dist.all_reduce(dist_tensor, op=dist.ReduceOp.SUM)
            global_avg_dist = (
                float(dist_tensor[0].item() / dist_tensor[1].item())
                if dist_tensor[1].item() > 0
                else None
            )
            counts_tensor = torch.tensor(
                [
                    int(getattr(active_genuine_oracle, "last_collected_count", 0)),
                    int(getattr(active_genuine_oracle, "last_topn_count", 0)),
                    int(getattr(active_genuine_oracle, "last_selected_count", 0)),
                ],
                device=f"cuda:{local_rank}",
                dtype=torch.long,
            )
            if world_size > 1:
                dist.all_reduce(counts_tensor, op=dist.ReduceOp.SUM)
            global_collected_states = int(counts_tensor[0].item())
            global_topn_selected = int(counts_tensor[1].item())
            global_final_m_selected = int(counts_tensor[2].item())
        else:
            global_avg_dist = None
            global_collected_states = None
            global_topn_selected = None
            global_final_m_selected = None

        # Rank 0 logs and updates dataset
        if local_rank == 0:
            log_payload = {
                "Total training steps": trainer.total_it,
                "epoch": iteration * cfg.num_epochs_per_update,
                "train/optimizations converged or TL reached": int(
                    total_converged_tensor.item()
                ),
                "train/new_conformations_total": int(total_count_tensor.item()),
            }
            if diversity_enabled:
                log_payload["train/diversity_pool_size"] = int(diversity_pool_size)
                log_payload["train/diversity_select_size"] = diversity_select_size
                if global_collected_states is not None:
                    log_payload["train/diversity_collected_states"] = global_collected_states
                if global_topn_selected is not None:
                    log_payload["train/diversity_topN_by_uncertainty"] = global_topn_selected
                if global_final_m_selected is not None:
                    log_payload["train/diversity_fps_selected_M"] = global_final_m_selected
                if global_avg_dist is not None:
                    log_payload["train/diversity_avg_dist_to_replay"] = global_avg_dist
            logger.log(log_payload)

        # Rank 0 receives fetched conformations; others return empty per collect_new_conformations
        if local_rank == 0:
            new_indices = train_dataset.add_samples(local_new_conformations)
        else:
            new_indices = []

        # Synchronize new samples across all ranks
        train_dataset.synchronize_new_samples(new_indices)
        if world_size > 1:
            dist.barrier()

        # Update the model
        update_model(
            trainer,
            train_dataloader,
            eval_dataloader,
            logger,
            iteration + 1,
            surrogate_oracle=surrogate_oracle,
            num_epochs=cfg.num_epochs_per_update,
            max_epochs=cfg.max_epochs_num,
            reset_optimizer=cfg.trainer.get("reset_optimizer_per_cycle", False),
        )
        # Release fragmented GPU memory that accumulated during training so the
        # collection loop's inference forward passes have a clean allocator state.
        torch.cuda.empty_cache()

        if local_rank == 0:
            epochs_completed += cfg.num_epochs_per_update
            # Save full checkpoint at specified frequency
            if epochs_completed % cfg.full_checkpoint_freq == 0:
                neural_oracle = (
                    surrogate_oracle.model
                    if isinstance(surrogate_oracle, NeuralOracle)
                    else None
                )
                save_checkpoint(
                    experiment_folder,
                    epochs_completed,
                    trainer,
                    train_dataset,
                    neural_oracle,
                    light_save=False,
                )
                if isinstance(surrogate_oracle, CatBoostOracle):
                    cb_path = os.path.join(
                        experiment_folder, f"catboost_model_{epochs_completed}.cbm"
                    )
                    surrogate_oracle.save_catboost(cb_path)

            # Save light checkpoint at specified frequency
            if epochs_completed % cfg.light_checkpoint_freq == 0:
                save_checkpoint(
                    experiment_folder,
                    epochs_completed,
                    trainer,
                    dataset=None,
                    neural_oracle=None,
                    light_save=True,
                )

    # Evaluate policy and save checkpoint after training is finished
    if local_rank == 0:
        # Update surrogate oracle in eval env
        step_metrics = {
            "Total_training_steps": trainer.total_it,
            "epoch": iteration * cfg.num_epochs_per_update,
        }
        step_metrics.update(
            evaluate_during_training(
                policy=eval_policy,
                actor=actor,
                env=eval_env,
                surrogate_oracle=surrogate_oracle,
                genuine_oracle=eval_genuine_oracle,
            )
        )
        logger.log(step_metrics, eval=True)
        logger.print_stats(step_metrics)
        save_checkpoint(
            experiment_folder,
            iteration + 1,
            trainer,
            train_dataset,
            neural_oracle,
            light_save=False,
        )


BASELINE_METRIC_PREFIX: dict[str, str] = {
    "train/": "baseline_train/",
    "eval/": "baseline_eval/",
}
AL_METRIC_PREFIX: dict[str, str] = {
    "train/": "al_train/",
    "eval/": "al_eval/",
}


def train_GOLF_integrated(cfg: DictConfig):
    """Integrated pipeline: Phase 1 (baseline training) + Phase 2 (active learning).

    Phase 1 trains from scratch on the full LMDB dataset while continuously
    updating the neural oracle via EMA.  Phase 2 continues with active learning,
    keeping the optimizer state and switching to the GOLFDataset with a fixed
    total number of training samples.

    If ``load_baseline`` / ``load_trainer`` checkpoints are provided in the
    config the Phase 1 is skipped entirely.
    """
    experiment_folder = create_exp_folder(cfg)
    # Initialize distributed environment
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=7200))
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)

    # ------------------------------------------------------------------
    # Shared eval data (used in both phases)
    # ------------------------------------------------------------------
    eval_dataset = instantiate(cfg.data.eval_dataset)
    eval_sampler = instantiate(cfg.data.eval_distributed_sampler, dataset=eval_dataset)
    eval_dataloader = instantiate(
        cfg.data.eval_dataloader, dataset=eval_dataset, sampler=eval_sampler
    )

    # ------------------------------------------------------------------
    # Initialize actor (NNP)
    # ------------------------------------------------------------------
    actor = instantiate(cfg.actor)
    if cfg.get("load_baseline", None):
        actor.load(cfg.load_baseline, remap=cfg.remap_baseline)
    elif cfg.get("load_trainer", None):
        actor.load(f"{cfg.load_trainer}_nnp", remap=cfg.remap_baseline)
    actor.train()

    total_params = sum(p.numel() for p in actor.parameters() if p.requires_grad)
    if local_rank == 0:
        print(f"Total trainable parameters: {total_params:,}")

    # ------------------------------------------------------------------
    # Logger (rank 0 only)
    # ------------------------------------------------------------------
    if local_rank == 0:
        logger = instantiate(cfg.logger, experiment_folder=experiment_folder)
        wandb.config.update(
            OmegaConf.to_container(cfg, resolve=True), allow_val_change=True
        )
        wandb.watch(actor)
    else:
        logger = None

    # ------------------------------------------------------------------
    # Neural oracle (surrogate) – needed even in Phase 1 for EMA updates
    # ------------------------------------------------------------------
    surrogate_oracle = instantiate(cfg.surrogate_oracle, model=actor)

    # ------------------------------------------------------------------
    # Decide whether to run Phase 1
    # ------------------------------------------------------------------
    skip_phase1 = cfg.get("load_baseline", None) is not None or cfg.get("load_trainer", None) is not None
    initial_training_epochs = cfg.get("initial_training_epochs", 0)
    if initial_training_epochs == 0:
        skip_phase1 = True

    epochs_completed = 0  # global epoch counter across both phases

    # ==================================================================
    # PHASE 1 – Baseline training on the full dataset
    # ==================================================================
    if not skip_phase1:
        if local_rank == 0:
            print("=" * 60)
            print("PHASE 1: Initial baseline training")
            print("=" * 60)

        # --- Phase 1 data pipeline (standard LMDB + DistributedSampler) ---
        baseline_train_dataset = instantiate(cfg.data.baseline_train_dataset)
        baseline_train_sampler = instantiate(
            cfg.data.baseline_train_distributed_sampler, dataset=baseline_train_dataset
        )
        baseline_train_dataloader = instantiate(
            cfg.data.baseline_train_dataloader,
            dataset=baseline_train_dataset,
            sampler=baseline_train_sampler,
        )

        # --- Phase 1 trainer ---
        num_train_batches = len(baseline_train_dataloader)
        trainer = instantiate(
            cfg.trainer,
            nnp=actor,
            onecycle_steps_per_epoch=num_train_batches,
            onecycle_epochs=cfg.max_epochs_num,
        )

        # Thresholds for early stopping in Phase 1
        energy_mae_threshold = cfg.get("energy_mae_threshold", None)
        force_mae_threshold = cfg.get("force_mae_threshold", None)

        for epoch in range(1, initial_training_epochs + 1):
            metrics = update_model(
                trainer,
                baseline_train_dataloader,
                eval_dataloader,
                logger,
                epoch,
                surrogate_oracle=surrogate_oracle,  # EMA update happens inside
                num_epochs=1,
                max_epochs=initial_training_epochs,
                metric_prefix=BASELINE_METRIC_PREFIX,
            )
            dist.barrier()
            epochs_completed = epoch

            # Save checkpoints at specified frequency
            if local_rank == 0:
                neural_oracle_model = (
                    surrogate_oracle.model
                    if isinstance(surrogate_oracle, NeuralOracle)
                    else None
                )
                if epoch % cfg.full_checkpoint_freq == 0:
                    save_checkpoint(
                        experiment_folder,
                        epoch,
                        trainer,
                        dataset=None,
                        neural_oracle=neural_oracle_model,
                        light_save=False,
                        phase_prefix="baseline_",
                    )
                if epoch % cfg.light_checkpoint_freq == 0:
                    save_checkpoint(
                        experiment_folder,
                        epoch,
                        trainer,
                        dataset=None,
                        neural_oracle=None,
                        light_save=True,
                        phase_prefix="baseline_",
                    )

                # Check early-stopping thresholds
                if (
                    energy_mae_threshold is not None
                    and force_mae_threshold is not None
                    and metrics.get("eval/energy_mae", float("inf")) <= energy_mae_threshold
                    and metrics.get("eval/force_mae", float("inf")) <= force_mae_threshold
                ):
                    print(
                        f"[Phase 1] Early stopping at epoch {epoch}: "
                        f"energy_mae={metrics.get('eval/energy_mae'):.6f} <= {energy_mae_threshold}, "
                        f"force_mae={metrics.get('eval/force_mae'):.6f} <= {force_mae_threshold}"
                    )
            dist.barrier()

            # Broadcast early-stop decision from rank 0
            should_stop = torch.zeros(1, dtype=torch.long, device=f"cuda:{local_rank}")
            if local_rank == 0:
                if (
                    energy_mae_threshold is not None
                    and force_mae_threshold is not None
                    and metrics.get("eval/energy_mae", float("inf")) <= energy_mae_threshold
                    and metrics.get("eval/force_mae", float("inf")) <= force_mae_threshold
                ):
                    should_stop.fill_(1)
            dist.broadcast(should_stop, src=0)
            if should_stop.item() == 1:
                break

        # Save Phase 1 final checkpoint
        if local_rank == 0:
            print(f"[Phase 1] Completed after {epochs_completed} epochs. Saving checkpoint...")
            neural_oracle_model = (
                surrogate_oracle.model
                if isinstance(surrogate_oracle, NeuralOracle)
                else None
            )
            save_checkpoint(
                experiment_folder,
                epochs_completed,
                trainer,
                dataset=None,
                neural_oracle=neural_oracle_model,
                light_save=False,
                phase_prefix="baseline_",
            )
        dist.barrier()
    else:
        if local_rank == 0:
            print("Phase 1 skipped (checkpoints provided or initial_training_epochs=0)")
        # Build the trainer and load from checkpoint
        # We still need a trainer for Phase 2, so create a temporary dataloader to
        # determine num_train_batches.  We'll re-create it properly below.
        trainer = None  # will be created in Phase 2 setup

    # ==================================================================
    # PHASE 2 – Active learning with fixed-total replay buffer
    # ==================================================================
    if local_rank == 0:
        print("=" * 60)
        print("PHASE 2: Active learning")
        print("=" * 60)

    # --- Phase 2 data pipeline (GOLFDataset with fixed_total_samples) ---
    al_train_dataset = instantiate(cfg.data.train_dataset)
    al_train_dataloader = instantiate(cfg.data.train_dataloader, dataset=al_train_dataset)

    # If the trainer was not created in Phase 1 (skipped), create it now
    if trainer is None:
        num_train_batches = len(al_train_dataloader)
        trainer = instantiate(
            cfg.trainer,
            nnp=actor,
            onecycle_steps_per_epoch=num_train_batches,
            onecycle_epochs=cfg.max_epochs_num,
            resettable_steps_per_cycle=cfg.num_epochs_per_update * num_train_batches,
        )
        if cfg.get("load_trainer", None):
            trainer.load(cfg.load_trainer)

    # --- Active learning components ---
    if cfg.genuine_oracle.get("train_genuine_oracle", None) and cfg.genuine_oracle.get(
        "eval_genuine_oracle", None
    ):
        train_genuine_oracle = instantiate(cfg.genuine_oracle.train_genuine_oracle)
        eval_genuine_oracle = instantiate(cfg.genuine_oracle.eval_genuine_oracle)
    else:
        train_genuine_oracle = instantiate(cfg.genuine_oracle)
        eval_genuine_oracle = train_genuine_oracle

    env = instantiate(cfg.wrapper.env, world_size=world_size, rank=local_rank)
    eval_env = instantiate(cfg.wrapper.eval_env, world_size=1, rank=0)

    policy = instantiate(cfg.policy.policy)
    eval_policy = instantiate(cfg.policy.eval_policy)

    # Number of active-learning iterations (max_epochs_num is AL-only)
    num_iterations = cfg.max_epochs_num // cfg.num_epochs_per_update

    for iteration in range(num_iterations):
        if world_size > 1:
            dist.barrier()

        # AL epoch counter (independent of Phase 1)
        al_epoch = iteration * cfg.num_epochs_per_update

        if local_rank == 0:
            if al_train_dataset.buffer_full:
                print(
                    f"Training stopped – reached maximum oracle calls after al_epoch {al_epoch}"
                )
                break

            # Evaluate policy at first iteration and at specified frequency
            if iteration % cfg.eval_freq == 0:
                step_metrics = {
                    "Total_training_steps": trainer.total_it,
                    "al_epoch": al_epoch,
                }
                eval_results = evaluate_during_training(
                    policy=eval_policy,
                    actor=actor,
                    env=eval_env,
                    surrogate_oracle=surrogate_oracle,
                    genuine_oracle=eval_genuine_oracle,
                )
                step_metrics.update(
                    _remap_metric_keys(eval_results, AL_METRIC_PREFIX)
                )
                logger.log(step_metrics, eval=True)
                logger.print_stats(step_metrics)

        # Ensure all ranks wait for evaluation before proceeding to collection
        if world_size > 1:
            dist.barrier()

        # --- Calibrate neural oracle threshold ---
        if cfg.calibration.enabled and isinstance(surrogate_oracle, NeuralOracle):
            if local_rank == 0:
                print(f"[Phase 2 – Iteration {iteration}] Running neural oracle calibration...")

            uncertainty_calculator = surrogate_oracle.uncertainty_calculator
            threshold = calibrate_neural_oracle_threshold(
                policy=policy,
                actor=actor,
                neural_oracle=surrogate_oracle,
                env=env,
                uncertainty_calculator=uncertainty_calculator,
                num_episodes=cfg.calibration.num_episodes,
                target_quantile=cfg.calibration.target_quantile,
                cos_threshold=cfg.calibration.cos_threshold,
            )
            surrogate_oracle.uncertainty_thresh = threshold

            if local_rank == 0:
                print(f"[Phase 2 – Iteration {iteration}] Calibrated uncertainty_thresh: {threshold:.6f}")
                if logger is not None:
                    logger.log(
                        {
                            "al_train/calibration/uncertainty_thresh": threshold,
                            "al_epoch": al_epoch,
                        },
                    )
            if world_size > 1:
                dist.barrier()

        # --- Collect new conformations ---
        if local_rank == 0:
            print(f"[Phase 2 – Iteration {iteration}] Collecting new conformations...")
        local_new_conformations, local_converged_or_TL, local_avg_dft_steps = (
            collect_new_conformations(
                env=env,
                policy=policy,
                actor=actor,
                surrogate_oracle=surrogate_oracle,
                genuine_oracle=train_genuine_oracle,
                logger=logger,
            )
        )

        # Gather counts
        local_count_tensor = torch.tensor(
            [len(local_new_conformations)], device=f"cuda:{local_rank}", dtype=torch.long
        )
        total_count_tensor = local_count_tensor.clone()
        if world_size > 1:
            dist.all_reduce(total_count_tensor, op=dist.ReduceOp.SUM)

        local_converged_tensor = torch.tensor(
            [local_converged_or_TL], device=f"cuda:{local_rank}", dtype=torch.long
        )
        total_converged_tensor = local_converged_tensor.clone()
        if world_size > 1:
            dist.all_reduce(total_converged_tensor, op=dist.ReduceOp.SUM)

        if local_rank == 0:
            al_collection_metrics = {
                "Total training steps": trainer.total_it,
                "al_epoch": al_epoch,
                "al_train/optimizations converged or TL reached": int(total_converged_tensor.item()),
                "al_train/new_conformations_total": int(total_count_tensor.item()),
            }
            if local_avg_dft_steps is not None:
                al_collection_metrics["al_train/avg_steps_to_dft_selection"] = local_avg_dft_steps
            logger.log(
                al_collection_metrics,
                metric_prefix=AL_METRIC_PREFIX,
            )

        # --- Update dataset ---
        if local_rank == 0:
            new_indices = al_train_dataset.add_samples(local_new_conformations)
        else:
            new_indices = []

        al_train_dataset.synchronize_new_samples(new_indices)
        if world_size > 1:
            dist.barrier()

        # --- Train the model ---
        update_model(
            trainer,
            al_train_dataloader,
            eval_dataloader,
            logger,
            iteration + 1,
            surrogate_oracle=surrogate_oracle,
            num_epochs=cfg.num_epochs_per_update,
            max_epochs=cfg.max_epochs_num,
            reset_optimizer=cfg.trainer.get("reset_optimizer_per_cycle", False),
            metric_prefix=AL_METRIC_PREFIX,
        )

        if local_rank == 0:
            al_epoch_after = (iteration + 1) * cfg.num_epochs_per_update
            neural_oracle_model = (
                surrogate_oracle.model
                if isinstance(surrogate_oracle, NeuralOracle)
                else None
            )
            if al_epoch_after % cfg.full_checkpoint_freq == 0:
                save_checkpoint(
                    experiment_folder,
                    al_epoch_after,
                    trainer,
                    al_train_dataset,
                    neural_oracle_model,
                    light_save=False,
                    phase_prefix="al_",
                )
            if al_epoch_after % cfg.light_checkpoint_freq == 0:
                save_checkpoint(
                    experiment_folder,
                    al_epoch_after,
                    trainer,
                    dataset=None,
                    neural_oracle=None,
                    light_save=True,
                    phase_prefix="al_",
                )

    # ------------------------------------------------------------------
    # Final evaluation and checkpoint
    # ------------------------------------------------------------------
    final_al_epoch = num_iterations * cfg.num_epochs_per_update
    if local_rank == 0:
        step_metrics = {
            "Total_training_steps": trainer.total_it,
            "al_epoch": final_al_epoch,
        }
        eval_results = evaluate_during_training(
            policy=eval_policy,
            actor=actor,
            env=eval_env,
            surrogate_oracle=surrogate_oracle,
            genuine_oracle=eval_genuine_oracle,
        )
        step_metrics.update(
            _remap_metric_keys(eval_results, AL_METRIC_PREFIX)
        )
        logger.log(step_metrics, eval=True)
        logger.print_stats(step_metrics)

        neural_oracle_model = (
            surrogate_oracle.model
            if isinstance(surrogate_oracle, NeuralOracle)
            else None
        )
        save_checkpoint(
            experiment_folder,
            final_al_epoch,
            trainer,
            al_train_dataset,
            neural_oracle_model,
            light_save=False,
            phase_prefix="al_",
        )


def evaluate(config: DictConfig) -> None:
    submitted_ids = []
    finished_ids = []
    redis_conn = redis.Redis(host=config.redis_host, port=config.redis_port, db=0)
    barrier = Counter()

    env = instantiate(config.env)
    policy = instantiate(config.policy)
    optimization_finished = torch.zeros(config.batch_size, dtype=torch.bool)
    n_conf = config.conf_number if config.conf_number > 0 else env.db_len
    assert n_conf >= config.batch_size

    # Initialize NNP
    actor = instantiate(config.actor)
    actor.load(config.agent_path, remap=config.remap)
    # actor.load_state_dict(
    #     torch.load(
    #         config.agent_path,
    #         map_location=f"cuda:{local_rank}",
    #     )
    # )
    actor.eval()

    # model = instantiate(config.model)
    # actor = Actor(nnp=model).to(f"cuda:{local_rank}")
    # actor.load_state_dict(
    #     torch.load(
    #         config.agent_path,
    #         map_location=f"cuda:{local_rank}",
    #     )
    # )
    # actor.eval()

    # Read atomrefs from config
    atomrefs = torch.tensor(config.atomrefs)

    batch = env.reset()
    if config.resume:
        metrics_ids = set(
            metric["conformation_id"]
            for metric in read_metrics(config.evaluation_metrics_path)
        )
        while set(env.conformation_ids).issubset(metrics_ids):
            batch = env.reset()

    reserve_db_ids(config.results_db_path, env.conformation_ids.copy())
    policy.reset(batch)

    early_stop_steps = list(sorted(config.eval_early_stop_steps))
    early_stop_step_reached = {
        early_stop_step: torch.full(config.batch_size, fill_value=-1)
        for early_stop_step in early_stop_steps
    }

    stats = {}
    if config.subtract_atomization_energy:
        atomization_energies = scatter(
            atomrefs[batch.z], batch.batch, dim_size=batch.num_graphs
        )
    else:
        atomization_energies = torch.zeros_like(batch.energy)
    initial_energies = batch.energy - atomization_energies
    for i, conformation_id in enumerate(env.conformation_ids):
        # optimal_energy = env.energy[i] + 1e-8
        if env.optimal_energy[i]:
            optimal_energy = env.optimal_energy[i] - atomization_energies[i]
        else:
            print(
                f"Optimal energy is not provided for conformation {conformation_id}"
                "Using initial energy as optimal energy."
            )
            optimal_energy = initial_energies[i]
        stats[conformation_id] = ConformationOptimizationStats(
            conformation_id=conformation_id,
            initial_energy_ground_truth=initial_energies[i].item(),
            optimal_energy_ground_truth=optimal_energy.item(),
        )

    start_time = time.perf_counter()
    pbar_optimization = tqdm(
        total=n_conf, mininterval=10, desc="Optimized conformations"
    )
    pbar_pct = tqdm(total=n_conf, mininterval=10, desc="Evaluated conformations")
    n_iters = torch.zeros(config.batch_size)
    while True:
        # Get current timesteps
        episode_timesteps = env.get_env_step()

        # Select next action
        select_action_result = policy.select_action(actor)
        actions = select_action_result["action"]
        energies = select_action_result["energy"]
        lbfgs_dones = select_action_result["done"].cpu().numpy()
        is_finite_action = select_action_result["is_finite_action"]
        n_iters_dones = select_action_result["n_iter"]
        n_atoms = [state.num_nodes for state in batch.to_data_list()]
        forces = select_action_result["forces"].split(n_atoms)

        # Handle non-finite actions
        non_finite_action_mask = ~is_finite_action & ~optimization_finished
        for i in np.where(non_finite_action_mask)[0]:
            conformation_id = env.conformation_ids[i]
            stats[conformation_id].non_finite_action = True
            stats[conformation_id].non_finite_action_step = episode_timesteps[i]

        finite_action_mask = torch.where(
            (~is_finite_action | optimization_finished)[batch.batch], 0.0, 1.0
        )[:, None]

        actions *= finite_action_mask
        # batch, dones, _ = env.step(actions)
        batch, dones, _ = env.step(select_action_result)
        dones = np.stack(dones)
        if lbfgs_dones is not None:
            dones = lbfgs_dones | dones
        dones = ~is_finite_action | dones
        n_iters += n_iters_dones
        steps = torch.tensor(env.get_env_step(), dtype=torch.long)

        if config.evaluate_initial_conformations:
            steps = torch.zeros(config.batch_size, dtype=torch.long)
            dones = torch.ones(config.batch_size, dtype=torch.bool)

        tasks = []

        # Handle dones and episode termination
        done_envs_ids = []
        for i, done in enumerate(dones):
            if not optimization_finished[i] and done:
                n_iters[i] = 0
                for _, flags in early_stop_step_reached.items():
                    flags[i] = -1
                done_envs_ids.append(i)
                conformation_id = env.conformation_ids[i]
                stats[conformation_id].done_step = steps[i].item()
                step_stats = StepStats(
                    n_iter=n_iters[i].item(),
                    energy=energies[i].item(),
                    force=forces[i].numpy(),
                )
                stats[conformation_id].step2stats[steps[i].item()] = step_stats
                # Calculate DFT energy if the episode is finished
                tasks.append(
                    (
                        conformation_id,
                        steps[i].item(),
                        env.molecules[i],
                    )
                )

        # Handle different time limits
        for early_stop_step in early_stop_steps:
            if torch.all(steps < early_stop_step).item():
                break

            early_stop_step_mask = (
                ~optimization_finished
                & (steps >= early_stop_step)
                & (early_stop_step_reached[early_stop_step] == -1)
            )
            for i in torch.where(early_stop_step_mask)[0]:
                if i not in torch.where(dones)[0]:
                    early_stop_step_reached[early_stop_step][i] = 1
                    conformation_id = env.conformation_ids[i]
                    step_stats = StepStats(
                        n_iter=n_iters[i].item(),
                        energy=energies[i].item(),
                        force=forces[i].numpy(),
                    )
                    stats[conformation_id].step2stats[early_stop_step] = step_stats
                    tasks.append(
                        (
                            conformation_id,
                            early_stop_step,
                            env.molecules[i],
                        )
                    )

        # Submit tasks
        for task in tasks:
            conformation_id, step, data = task
            pyg_data_dict = {k: v.tolist() for k, v in task[2].to_dict().items()}
            new_task = (conformation_id, step, pyg_data_dict)

            task_id = add_task(redis_conn, new_task, verbose=config.verbose)
            pbar_optimization.update(1)

            submitted_ids.append((conformation_id, step, task_id))
            barrier[conformation_id] += 1

            if len(submitted_ids) + len(finished_ids) == n_conf:
                break

        to_remove = []
        for conformation_id, step, task_id in submitted_ids:
            # Wait for the result from the server
            result = get_result(redis_conn, task_id, config.verbose)
            if result is None:
                continue

            # Process the result
            finished_ids.append((conformation_id, step, task_id))
            to_remove.append((conformation_id, step, task_id))

            conformation_id, step, energy, force = result
            if energy is None:
                print(
                    f"DFT did not converged: conformation_id={conformation_id} step={step}",
                    flush=True,
                )
            else:
                # Retrieve atomic numbers from results_db and compute atomization energy
                energy -= get_atomization_energy(
                    config.results_db_path, conformation_id, atomrefs
                ).item()

            step_stats = stats[conformation_id].step2stats[step]
            step_stats.energy_ground_truth = energy
            step_stats.force_ground_truth = force
            barrier[conformation_id] -= 1

            # Evaluation finished for conformation
            if barrier[conformation_id] == 0:
                # Write energy and forces for the final conformation to db
                update_data_in_db(
                    config.results_db_path, conformation_id, energy, force
                )
                log_conformation_optimization_stats(
                    stats[conformation_id], config.evaluation_metrics_path
                )
                del stats[conformation_id]
                del barrier[conformation_id]
                pbar_pct.update(1)

        # Remove completed tasks from submitted_ids
        for item in to_remove:
            submitted_ids.remove(item)

        if len(done_envs_ids) > 0:
            conformation_ids = [env.conformation_ids[i] for i in done_envs_ids]
            molecules_list = [env.molecules[i].clone() for i in done_envs_ids]
            smiles_list = [env.smiles[i] for i in done_envs_ids]
            initial_energies_list = [initial_energies[i].item() for i in done_envs_ids]
            optimal_energies_list = [env.optimal_energy[i] for i in done_envs_ids]
            write_to_db(
                config.results_db_path,
                conformation_ids,
                molecules_list,
                smiles_list,
                initial_energies_list,
                optimal_energies_list,
            )

        # Forcibly flag that conformation optimization has completed.
        # It is important that at the end the conformations that are
        # no longer updated are not sent for DFT calculation again.
        for i in done_envs_ids[
            max(
                0,
                n_conf
                - len(submitted_ids)
                - len(finished_ids)
                - config.batch_size
                + len(done_envs_ids),
            ) :
        ]:
            optimization_finished[i] = True
        envs_to_reset = done_envs_ids[
            : max(
                0,
                n_conf
                - len(submitted_ids)
                - len(finished_ids)
                - config.batch_size
                + len(done_envs_ids),
            )
        ]
        if len(envs_to_reset) > 0:
            reset_states = env.reset(env_indices=envs_to_reset)
            policy.reset(reset_states, indices=envs_to_reset)
            batch = recollate_batch(batch, envs_to_reset, reset_states)
            conformation_ids = [env.conformation_ids[i] for i in envs_to_reset]
            reserve_db_ids(config.results_db_path, conformation_ids)

        if config.subtract_atomization_energy:
            atomization_energies = scatter(
                atomrefs[batch.z], batch.batch, dim_size=batch.num_graphs
            )
        else:
            atomization_energies = torch.zeros_like(batch.energy)
        initial_energies = batch.energy - atomization_energies
        for i in envs_to_reset:
            conformation_id = env.conformation_ids[i]
            if env.optimal_energy[i]:
                optimal_energy = env.optimal_energy[i] - atomization_energies[i]
            else:
                print(
                    f"Optimal energy is not provided for conformation {conformation_id}"
                    "Using initial energy as optimal energy."
                )
                optimal_energy = initial_energies[i]
            stats[conformation_id] = ConformationOptimizationStats(
                conformation_id=conformation_id,
                initial_energy_ground_truth=initial_energies[i].item(),
                optimal_energy_ground_truth=optimal_energy.item(),
            )

        # Break if all conformations have been optimized
        if len(submitted_ids) + len(finished_ids) == n_conf:
            print("Processed all conformations")
            break

    pbar_optimization.close()

    # Process any remaining submitted tasks
    while submitted_ids:
        to_remove = []
        for conformation_id, step, task_id in submitted_ids:
            # Wait for the result from the server
            result = get_result(redis_conn, task_id, config.verbose)
            if result is None:
                continue  # Skip this one for now and check again later

            finished_ids.append((conformation_id, step, task_id))
            to_remove.append((conformation_id, step, task_id))

            conformation_id, step, energy, force = result
            if energy is None:
                print(
                    f"DFT did not converge: conformation_id={conformation_id} step={step}",
                    flush=True,
                )
            else:
                # Retrieve atomic numbers from results_db and compute atomization energy
                energy -= get_atomization_energy(
                    config.results_db_path, conformation_id, atomrefs
                ).item()
            step_stats = stats[conformation_id].step2stats[step]
            step_stats.energy_ground_truth = energy
            step_stats.force_ground_truth = force
            barrier[conformation_id] -= 1
            if barrier[conformation_id] == 0:
                update_data_in_db(
                    config.results_db_path, conformation_id, energy, force
                )
                log_conformation_optimization_stats(
                    stats[conformation_id], config.evaluation_metrics_path
                )
                del stats[conformation_id]
                del barrier[conformation_id]
                pbar_pct.update(1)

        # Remove completed tasks from submitted_ids
        for item in to_remove:
            submitted_ids.remove(item)

        # If we didn't get any results this iteration, wait a bit before trying again
        if not to_remove:
            time.sleep(5)

    pbar_pct.close()
    time_elapsed = time.perf_counter() - start_time

    print(
        f"""Time elapsed: {datetime.timedelta(seconds=time_elapsed)}.
            Optimizations per second: {round(n_conf / time_elapsed, 3)}"""
    )

    # Log evaluation results to wandb
    wandb.init(project=config.project_name, save_code=True, name=config.exp_name)

    # Log config
    wandb.config.update(
        OmegaConf.to_container(config, resolve=True), allow_val_change=True
    )

    # Prepare metrics for wandb logging
    metrics = read_metrics(config.evaluation_metrics_path)

    if metrics is None:
        raise ValueError("Could not read evaluation metrics.")

    # Compute summary statistics
    success_count = 0.0
    divergence_count = 0.0
    avg_pct_optimized = 0.0
    avg_delta_to_optimal = 0.0
    for metric in metrics:
        success_count += metric["success"]
        divergence_count += metric["divergence"]
        if metric["pct_of_minimized_energy"]:
            avg_pct_optimized += metric["pct_of_minimized_energy"]
        if metric["delta_to_optimal_energy"]:
            avg_delta_to_optimal += metric["delta_to_optimal_energy"]
    # success_pct = (success_count / len(metrics)) * 100
    # divergence_pct = (divergence_count / len(metrics)) * 100
    # avg_pct_optimized = avg_pct_optimized / len(metrics) * 100
    # avg_delta_to_optimal = avg_delta_to_optimal / len(metrics)

    converged_count = len(metrics) - divergence_count
    success_pct = (success_count / converged_count) * 100
    divergence_pct = (divergence_count / len(metrics)) * 100
    avg_pct_optimized = avg_pct_optimized / converged_count * 100
    avg_delta_to_optimal = avg_delta_to_optimal / converged_count

    # Collect done_step values for distribution visualization
    done_steps = [metric["done_step"] for metric in metrics]

    # Add summary metrics
    summary_metrics = {
        "total_conformations": n_conf,
        "success_pct": success_pct,
        "success_count": success_count,
        "divergence_pct": divergence_pct,
        "divergence_count": divergence_count,
        "avg_pct_optimized_energy": float(avg_pct_optimized),
        "avg_delta_to_optimal_energy": float(avg_delta_to_optimal),
        "time_elapsed_seconds": time_elapsed,
        "optimizations_per_second": round(n_conf / time_elapsed, 3),
    }

    # Extract step-specific metrics
    if early_stop_steps:
        step_metrics = defaultdict(lambda: defaultdict(list))
        for metric in metrics:
            for key, value in metric.items():
                if "@step:" in key and value is not None:
                    metric_name, step = key.split("@step:")
                    if int(step) in early_stop_steps:
                        step_metrics[metric_name][int(step)].append(value)

        step_plot_data = defaultdict(list)
        for metric_name, steps_data in step_metrics.items():
            for step in sorted(steps_data.keys()):
                values = np.array(steps_data[step])
                mean_val = np.mean(values)
                std_val = np.std(values)
                step_plot_data[metric_name].append((step, mean_val, std_val))
                summary_metrics[f"{metric_name}_mean_step_{step}"] = mean_val
                summary_metrics[f"{metric_name}_std_step_{step}"] = std_val

        # Log step metrics explicitly as wandb line plots
        for metric_name, data in step_plot_data.items():
            data_sorted = sorted(data, key=lambda x: x[0])
            steps, means, stds = zip(*data_sorted)
            table_data = []
            for step, mean, std in zip(steps, means, stds):
                table_data.append([step, mean, "mean"])
                table_data.append([step, mean + std, "mean+std"])
                table_data.append([step, mean - std, "mean-std"])
            table = wandb.Table(data=table_data, columns=["step", "value", "series"])
            wandb.log(
                {
                    f"{metric_name}": wandb.plot.line(
                        table,
                        x="step",
                        y="value",
                        stroke="series",
                        title=f"{metric_name} with std deviation",
                    )
                }
            )

    print(json.dumps(summary_metrics, indent=2))
    # Log summary metrics as a table
    summary_metrics_data = []
    for metric_name, value in summary_metrics.items():
        summary_metrics_data.append([metric_name, value])
    summary_table = wandb.Table(data=summary_metrics_data, columns=["Metric", "Value"])
    wandb.log({"summary_metrics": summary_table})

    # Log done_step distribution
    if done_steps:
        wandb.log(
            {
                "done_step_distribution": wandb.Histogram(
                    sequence=np.array(done_steps),
                    num_bins=20,
                ),
            }
        )

    wandb.finish()
