"""Simulate active learning by replaying a saved replay buffer — no DFT required."""

import datetime
import os

import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from hydra.utils import instantiate

from GOLF.pipelines import AL_METRIC_PREFIX
from GOLF.train import save_checkpoint, update_model
from GOLF.utils import create_exp_folder, seed_everything

# ============================================================
#  TUNABLE HYPERPARAMETERS  (edit here, or override via env var)
# ============================================================
BASE_LR = float(os.environ.get("SIM_BASE_LR", 5e-5))
MIN_LR = float(os.environ.get("SIM_MIN_LR", 1e-7))
WARMUP_LR = float(os.environ.get("SIM_WARMUP_LR", 1e-8))
WARMUP_FRACTION = float(os.environ.get("SIM_WARMUP_FRACTION", 0.1))
NUM_EPOCHS_PER_CYCLE = int(os.environ.get("SIM_NUM_EPOCHS_PER_CYCLE", 5))
REPLAY_BUFFER_SAMPLE_PCT = float(os.environ.get("SIM_REPLAY_BUFFER_SAMPLE_PCT", 0.5))
NUMBER_OF_BASE_DATASET_SAMPLES = int(os.environ.get("SIM_NUMBER_OF_BASE_DATASET_SAMPLES", 10000))
CONFORMATIONS_PER_CYCLE = int(os.environ.get("SIM_CONFORMATIONS_PER_CYCLE", 1000))
RESET_OPTIMIZER_PER_CYCLE = os.environ.get("SIM_RESET_OPTIMIZER", "false").strip().lower() in ("1", "true", "yes", "on")
EXP_NAME = os.environ.get("SIM_EXP_NAME", "")  # "" => keep config default
SIM_RUN_DIR = os.environ.get("SIM_RUN_DIR", "")  # "" => use create_exp_folder (timestamped)
SIM_PROJECT_NAME = os.environ.get("SIM_PROJECT_NAME", "")  # "" => keep config default
# ============================================================

try:
    OmegaConf.register_new_resolver("to_int", lambda x: int(x))
except ValueError:
    pass


def build_overrides() -> list[str]:
    overrides = [
        f"trainer.optimizer.lr={BASE_LR}",
        f"trainer.lr_scheduler.base_lr={BASE_LR}",
        f"trainer.lr_scheduler.min_lr={MIN_LR}",
        f"trainer.lr_scheduler.warmup_lr={WARMUP_LR}",
        f"trainer.lr_scheduler.warmup_fraction={WARMUP_FRACTION}",
        f"num_epochs_per_update={NUM_EPOCHS_PER_CYCLE}",
        f"data.train_dataset.replay_buffer_sample_pct={REPLAY_BUFFER_SAMPLE_PCT}",
        f"data.train_dataset.number_of_base_dataset_samples={NUMBER_OF_BASE_DATASET_SAMPLES}",
        f"conformations_per_cycle={CONFORMATIONS_PER_CYCLE}",
        f"++reset_optimizer_per_cycle={str(RESET_OPTIMIZER_PER_CYCLE).lower()}",
    ]
    if EXP_NAME:
        overrides.append(f"exp_name={EXP_NAME}")
    if SIM_PROJECT_NAME:
        overrides.append(f"project_name={SIM_PROJECT_NAME}")
    return overrides


def main():
    config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "configs"))
    with initialize_config_dir(version_base="1.2", config_dir=config_dir):
        cfg = compose(config_name="simulate_GOLF_mve", overrides=build_overrides())

    seed_everything(cfg.seed)

    experiment_folder = SIM_RUN_DIR if SIM_RUN_DIR else create_exp_folder(cfg)
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=7200))
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    if local_rank == 0:
        os.makedirs(experiment_folder, exist_ok=True)

    train_dataset = instantiate(cfg.data.train_dataset)
    train_dataloader = instantiate(cfg.data.train_dataloader, dataset=train_dataset)
    eval_dataset = instantiate(cfg.data.eval_dataset)
    eval_sampler = instantiate(cfg.data.eval_distributed_sampler, dataset=eval_dataset)
    eval_dataloader = instantiate(cfg.data.eval_dataloader, dataset=eval_dataset, sampler=eval_sampler)

    actor = instantiate(cfg.actor)
    if cfg.get("load_baseline", None):
        actor.load(cfg.load_baseline, remap=cfg.remap_baseline)
    actor.train()

    if local_rank == 0:
        logger = instantiate(cfg.logger, experiment_folder=experiment_folder)
        logger.log_config(OmegaConf.to_container(cfg, resolve=True))
        logger.watch_model(actor)
    else:
        logger = None

    num_train_batches = len(train_dataloader)
    trainer = instantiate(
        cfg.trainer, nnp=actor,
        onecycle_steps_per_epoch=num_train_batches,
        onecycle_epochs=cfg.max_epochs_num,
        resettable_steps_per_cycle=cfg.num_epochs_per_update * num_train_batches,
    )

    if local_rank == 0:
        ckpt = torch.load(cfg.saved_buffer_path, map_location="cpu")
        saved_states = [s for s in ckpt["states"] if s is not None]
    else:
        saved_states = []
    total_tensor = torch.tensor([len(saved_states)], device=f"cuda:{local_rank}", dtype=torch.long)
    if world_size > 1:
        dist.broadcast(total_tensor, src=0)
    total_saved = int(total_tensor.item())

    conformations_per_cycle = cfg.conformations_per_cycle
    num_iterations = -(-total_saved // conformations_per_cycle)  # ceil
    if local_rank == 0:
        print(f"[simulate] replaying {total_saved} confs, {conformations_per_cycle}/cycle -> {num_iterations} cycles, {cfg.num_epochs_per_update} epochs/cycle")

    for iteration in range(num_iterations):
        if world_size > 1:
            dist.barrier()
        if local_rank == 0:
            start = iteration * conformations_per_cycle
            chunk = saved_states[start:start + conformations_per_cycle]
            new_indices = train_dataset.add_samples(chunk)
        else:
            new_indices = []
        train_dataset.synchronize_new_samples(new_indices)
        if world_size > 1:
            dist.barrier()

        update_model(
            trainer, train_dataloader, eval_dataloader, logger, iteration + 1,
            surrogate_oracle=None,
            num_epochs=cfg.num_epochs_per_update,
            max_epochs=cfg.max_epochs_num,
            reset_optimizer=cfg.get("reset_optimizer_per_cycle", False),
            metric_prefix=AL_METRIC_PREFIX,
        )
        torch.cuda.empty_cache()

        if local_rank == 0:
            epochs_completed = (iteration + 1) * cfg.num_epochs_per_update
            if epochs_completed % cfg.full_checkpoint_freq == 0:
                save_checkpoint(experiment_folder, epochs_completed, trainer, train_dataset, neural_oracle=None, light_save=False)
            if epochs_completed % cfg.light_checkpoint_freq == 0:
                save_checkpoint(experiment_folder, epochs_completed, trainer, dataset=None, neural_oracle=None, light_save=True)

    if local_rank == 0:
        save_checkpoint(experiment_folder, num_iterations * cfg.num_epochs_per_update, trainer, dataset=None, neural_oracle=None, light_save=True)
        # Stable-named final checkpoint so downstream eval can find it deterministically.
        save_checkpoint(experiment_folder, "final", trainer, dataset=None, neural_oracle=None, light_save=True)
        print(f"[simulate] done -> {experiment_folder}")


if __name__ == "__main__":
    main()
