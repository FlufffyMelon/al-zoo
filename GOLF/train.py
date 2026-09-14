import glob
import os
import time
from contextlib import nullcontext
from typing import Any, Dict, List, Optional
import numpy as np
import json

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.functional import l1_loss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from GOLF.data.GOLF_dataset import GOLFDataset
from GOLF.uncertainty.surrogate_oracles import NeuralOracle, RdkitOracle
from GOLF.logger import Logger
from GOLF.utils import load_checkpoint_with_remapping
from GOLF.utils.dens import DeNSParams, corrupt_batch
from GOLF.utils.schedulers import is_resettable_scheduler, is_resettable_scheduler_class


def _find_model_flag(module, name: str) -> Optional[bool]:
    """Locate a boolean flag on the potential inside the actor wrappers."""
    seen, stack = set(), [module]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if hasattr(current, name):
            return bool(getattr(current, name))
        for attr in ("module", "nnp"):
            child = getattr(current, attr, None)
            if isinstance(child, nn.Module):
                stack.append(child)
    return None


def _find_direct_prediction(module) -> Optional[bool]:
    """Locate ``direct_prediction`` on the potential inside the actor wrappers."""
    return _find_model_flag(module, "direct_prediction")


def _require_direct_forces(nnp: nn.Module, amp_dtype: str) -> None:
    """Refuse AMP for models whose forces come from autograd.

    With ``direct_prediction=False`` the forces are ``-dE/dx``, so training needs
    a double backward through the whole network. Under fp16 that second-order
    graph loses the small force-gradient magnitudes to underflow, and the
    GradScaler cannot compensate because it only scales the outer loss. Direct
    force heads are a single forward and are safe.
    """
    direct = _find_direct_prediction(nnp)
    if direct is True:
        return
    reason = (
        "the model predicts forces via autograd (direct_prediction=False)"
        if direct is False
        else (
            f"could not find `direct_prediction` on {type(nnp).__name__}; AMP is "
            "only validated for models that expose it and set it to True"
        )
    )
    raise ValueError(
        f"use_amp={amp_dtype!r} is not supported here: {reason}. Set "
        "model.direct_prediction=true to use mixed precision, or turn off "
        "trainer.use_amp."
    )


class GOLFTrainer:
    """
    A trainer class for Distributed Data Parallel (DDP) training of
    a policy model that predicts molecular energy and forces.
    """

    def __init__(
        self,
        nnp: nn.Module,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        energy_loss: torch.nn.Module,
        force_loss: torch.nn.Module,
        energy_loss_coef: float,
        force_loss_coef: float,
        batch_size: int,
        clip_value: float,
        onecycle_steps_per_epoch: Optional[int] = None,
        onecycle_epochs: Optional[int] = None,
        resettable_steps_per_cycle: Optional[int] = None,
        grad_accumulation_steps: int = 1,
        use_amp: bool = False,
        amp_dtype: str = "float16",
        stress_loss: Optional[torch.nn.Module] = None,
        stress_loss_coef: float = 0.0,
        dens: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Args:
            nnp (nn.Module): Encapsulates the neural network model
            optimizer (torch.optim.Optimizer): Optimizer for the model
            lr_scheduler (torch.optim.lr_scheduler.LRScheduler): Learning rate scheduler
            energy_loss (torch.nn.Module): Energy loss function
            force_loss (torch.nn.Module): Force loss function
            energy_loss_coef (float): Coefficient for energy loss
            force_loss_coef (float): Coefficient for force loss
            batch_size (int): Batch size for training
            clip_value (float): Value to clip gradients
            onecycle_steps_per_epoch (int, optional): Steps per epoch for OneCycleLR
            onecycle_epochs (int, optional): Total epochs for OneCycleLR
            resettable_steps_per_cycle (int, optional): Steps per cycle for resettable schedulers
            grad_accumulation_steps (int): Number of batches to accumulate
                gradients over before stepping the optimizer. The effective
                batch size becomes
                ``batch_size * world_size * grad_accumulation_steps``.
                1 (the default) reproduces the previous behaviour exactly.
            use_amp (bool): Run the forward and loss in mixed precision with a
                GradScaler. Only supported for models that predict forces
                directly (``direct_prediction=True``); see _require_direct_forces.
            amp_dtype (str): "float16" (needs the scaler) or "bfloat16" (wider
                range, no scaling needed, but slower on pre-Ampere hardware).
            stress_loss (torch.nn.Module, optional): Stress loss function. None
                (the default) trains on energy and forces only, which is what
                every molecular config does. Setting it requires a model built
                with ``regress_stress=True`` and a dataset that carries a
                ``stress`` field; both are checked on the first batch.
            stress_loss_coef (float): Coefficient for the stress loss.
            dens (dict, optional): DeNS (Denoising Non-Equilibrium Structures)
                settings -- ``prob``, ``std``, ``corrupt_ratio``,
                ``strict_max_ratio``, ``coefficient``; see
                ``GOLF.utils.dens.DeNSParams`` for their meaning and defaults.
                None (the default) turns it off, which every existing config
                does. Setting it requires a model built with ``use_dens=True``.
        """
        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.world_size = dist.get_world_size()

        # Wrap nnp in DDP
        self.nnp = DDP(
            nnp.to(self.local_rank),
            device_ids=[self.local_rank],
            output_device=self.local_rank,
            # gradient_as_bucket_view=True,
            gradient_as_bucket_view=False,  # Changed from True to False to fix stride mismatch warning
        )

        self.optimizer = optimizer(self.nnp.parameters())

        if grad_accumulation_steps < 1:
            raise ValueError(
                f"grad_accumulation_steps must be >= 1, got {grad_accumulation_steps}"
            )
        self.grad_accumulation_steps = int(grad_accumulation_steps)
        # Counts batches seen since the last optimizer step.
        self._accumulated_batches = 0
        self._last_grad_norm = 0.0

        self.use_amp = bool(use_amp)
        self.amp_dtype = getattr(torch, amp_dtype)
        if self.use_amp:
            _require_direct_forces(nnp, amp_dtype)
        # float16 needs loss scaling; bfloat16 has the range not to. The scaler
        # is a transparent passthrough when disabled, so the update path stays
        # single regardless.
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype is torch.float16
        )
        self._skipped_steps = 0

        # Construct scheduler based on type.
        # Callers hand over batch counts; per-batch schedulers advance once per
        # optimizer step, so the horizon must be converted or OneCycleLR will
        # raise once it is stepped past total_steps.
        if lr_scheduler.func is torch.optim.lr_scheduler.OneCycleLR:
            assert onecycle_steps_per_epoch and onecycle_epochs, (
                "OneCycleLR requires steps_per_epoch and epochs"
            )
            # total_steps rather than steps_per_epoch/epochs: the two are
            # mutually exclusive in OneCycleLR, and only the total can express a
            # horizon that does not divide evenly by the accumulation factor.
            # Rounded up, so we under-run the schedule rather than over-step it.
            self.lr_scheduler = lr_scheduler(
                self.optimizer,
                total_steps=self._to_optimizer_steps(
                    onecycle_steps_per_epoch * onecycle_epochs
                ),
            )
        elif is_resettable_scheduler_class(lr_scheduler.func):
            assert resettable_steps_per_cycle, (
                f"{lr_scheduler.func.__name__} requires resettable_steps_per_cycle"
            )
            self.lr_scheduler = lr_scheduler(
                self.optimizer,
                steps_per_cycle=self._to_optimizer_steps(resettable_steps_per_cycle),
            )
        else:
            self.lr_scheduler = lr_scheduler(self.optimizer)

        self.energy_loss = energy_loss
        self.force_loss = force_loss
        self.stress_loss = stress_loss
        self.energy_loss_coef = energy_loss_coef
        self.force_loss_coef = force_loss_coef
        self.stress_loss_coef = stress_loss_coef
        if self.stress_loss is not None and not _find_model_flag(
            nnp, "regress_stress"
        ):
            raise ValueError(
                "a stress_loss was configured but the model does not regress "
                "stress. Set model.regress_stress=true, or drop "
                "trainer.stress_loss."
            )

        # DictConfig from hydra is a Mapping; dict() makes it plain for the
        # frozen dataclass.
        self.dens = None if dens is None else DeNSParams(**dict(dens))
        model_has_dens = bool(_find_model_flag(nnp, "use_dens"))
        if self.dens is not None and not model_has_dens:
            raise ValueError(
                "trainer.dens was configured but the model has no DeNS modules. "
                "Set model.use_dens=true, or drop trainer.dens."
            )
        if self.dens is None and model_has_dens and self.local_rank == 0:
            # Legitimate (fine-tuning a DeNS-pretrained model without it), but
            # the modules then run every train step for nothing, and decoupled
            # weight decay keeps shrinking their weights with no gradient
            # pulling back.
            print(
                "[GOLFTrainer] model.use_dens=true but trainer.dens is not set: "
                "the DeNS modules run with nothing to denoise."
            )
        self.batch_size = batch_size
        self.clip_value = clip_value
        self.total_it = 0

    def _to_optimizer_steps(self, num_batches: int) -> int:
        """Convert a count of batches into the number of optimizer steps it yields."""
        # Ceil division: a trailing partial group still produces a step.
        return max(1, -(-int(num_batches) // self.grad_accumulation_steps))

    def _is_per_batch_scheduler(self) -> bool:
        """Check if scheduler should be stepped per-batch (not per-epoch)."""
        return isinstance(
            self.lr_scheduler, torch.optim.lr_scheduler.OneCycleLR
        ) or is_resettable_scheduler(self.lr_scheduler)

    def step_scheduler(self, metrics: Dict = None) -> None:
        """Step the LR scheduler (called once per epoch). Per-batch schedulers are stepped in update()."""
        if self._is_per_batch_scheduler():
            return
        if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.lr_scheduler.step(metrics.get("eval/loss"))
        else:
            self.lr_scheduler.step()

    def reset_for_new_cycle(
        self, steps_per_cycle: int = None, reset_optimizer: bool = False
    ) -> None:
        """Reset scheduler and optionally optimizer for a new data collection cycle.

        ``steps_per_cycle`` arrives as a batch count (update_model passes
        ``num_epochs * len(train_dataloader)``) and is converted to optimizer
        steps here.
        """
        # Drop any gradients left over from a partial accumulation group so the
        # new cycle starts clean.
        self.optimizer.zero_grad(set_to_none=True)
        self._accumulated_batches = 0

        if steps_per_cycle is not None:
            steps_per_cycle = self._to_optimizer_steps(steps_per_cycle)

        if reset_optimizer:
            # Reset optimizer state while preserving param_groups config
            for group in self.optimizer.param_groups:
                for p in group["params"]:
                    self.optimizer.state[p] = {}
            if self.local_rank == 0:
                print("[GOLFTrainer] Reset optimizer state")

        if is_resettable_scheduler(self.lr_scheduler):
            self.lr_scheduler.reset(steps_per_cycle=steps_per_cycle)
            if self.local_rank == 0:
                print(
                    f"[GOLFTrainer] Reset scheduler. LR: {self.optimizer.param_groups[0]['lr']:.2e}"
                )

    def update(self, batch: Batch) -> Dict[str, float]:
        metrics = {}

        batch = batch.to(self.local_rank)

        self._accumulated_batches += 1
        is_boundary = self._accumulated_batches >= self.grad_accumulation_steps

        # DDP all-reduces gradients during backward. On non-boundary batches
        # that traffic is wasted, since the gradients are not consumed until the
        # group closes, so suppress it and sync once per optimizer step.
        sync_context = (
            self.nnp.no_sync()
            if (not is_boundary and isinstance(self.nnp, DDP))
            else nullcontext()
        )

        with sync_context:
            metrics, output, total_loss = self._forward_backward(batch)

        if is_boundary:
            # Undo the AMP loss scaling before clipping, so clip_value stays in
            # real gradient units. No-op when AMP is off.
            self.scaler.unscale_(self.optimizer)

            # Clip gradients
            grad_norm = nn.utils.clip_grad_norm_(
                self.nnp.parameters(), self.clip_value
            )
            self._last_grad_norm = float(grad_norm)

            # Update. Under AMP the scaler skips the step when the gradients
            # contain inf/nan and lowers the scale instead; a drop in scale is
            # how that is detected.
            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            step_skipped = self.scaler.get_scale() < scale_before
            if step_skipped:
                self._skipped_steps += 1

            self.optimizer.zero_grad(set_to_none=True)
            self._accumulated_batches = 0

            # Per-batch scheduler step (once per optimizer step, not per batch).
            # Skipped steps did not move the weights, so the schedule should not
            # advance either.
            if self._is_per_batch_scheduler() and not step_skipped:
                self.lr_scheduler.step()

            # Increase iteration count
            if not step_skipped:
                self.total_it += 1
        else:
            grad_norm = torch.tensor(
                self._last_grad_norm, device=self.local_rank, dtype=torch.float
            )

        return self._reduce_and_log(metrics, output, total_loss, grad_norm, batch)

    def _forward_backward(self, batch: Batch):
        """Forward pass and backward for a single (micro-)batch."""
        metrics = {}

        # DeNS: with probability dens.prob, move some atoms and ask the model to
        # recover the displacement. corrupt_batch returns a copy, so the
        # caller's batch -- which update() later hands to _reduce_and_log, and
        # which in the AL loop may belong to a replay buffer -- keeps its clean
        # geometry. The draw is per rank; the model runs the DeNS modules on
        # every train step regardless, so DDP sees the same parameters used on
        # every rank either way.
        dens_active = False
        if self.dens is not None and torch.rand(()).item() < self.dens.prob:
            batch = corrupt_batch(batch, self.dens)
            dens_active = batch.denoising_pos_forward

        # Mixed precision covers the forward and the loss only; the backward
        # runs outside autocast, as autocast requires.
        with torch.autocast(
            device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp
        ):
            # Forward pass
            output = self.nnp(batch, train=True)
            predicted_energy = output["energy"]
            predicted_forces = output["forces"]

            # Create additional_outputs dict to the loss functions
            additional_energy_outputs = {
                k: v for k, v in output.items() if k in ["energy_variance"]
            }
            # Include MVE variance and Deep Evidential parameters (nu, alpha, beta)
            additional_force_outputs = {
                k: v
                for k, v in output.items()
                if k in ["forces_variance", "nu", "alpha", "beta"]
            }

            # Compute losses
            energy_loss_value = self.energy_loss(
                predicted_energy, batch.energy, batch.batch, **additional_energy_outputs
            )
            if dens_active:
                # A corrupted batch is scored by _dens_hybrid_loss below, not by
                # the force loss. The force loss still runs -- on the clean atoms
                # (strict_max_ratio < 1 guarantees every structure keeps one) and
                # without gradient -- because it all-reduces, so every rank must
                # call it every step, and because train/force_loss should stay
                # one quantity whether or not the step was corrupted.
                keep = ~batch.noise_mask
                with torch.no_grad():
                    force_loss_value = self.force_loss(
                        predicted_forces[keep],
                        batch.forces[keep],
                        batch.batch[keep],
                        **{k: v[keep] for k, v in additional_force_outputs.items()},
                    )
                total_loss = self.energy_loss_coef * energy_loss_value
                # The variance head is not scored on a corrupted batch, but DDP
                # needs every parameter in the graph on every rank on every
                # step. A zero-weighted term puts it there with an exactly zero
                # gradient.
                for extra in additional_force_outputs.values():
                    total_loss = total_loss + 0.0 * extra.sum()
            else:
                force_loss_value = self.force_loss(
                    predicted_forces, batch.forces, batch.batch, **additional_force_outputs
                )
                total_loss = (
                    self.force_loss_coef * force_loss_value
                    + self.energy_loss_coef * energy_loss_value
                )

            stress_loss_value = None
            if self.stress_loss is not None:
                predicted_stress = self._require_stress(output, batch)
                stress_target = batch.stress.view(predicted_stress.shape)
                if dens_active:
                    # Moving atoms changes the stress and the label is the clean
                    # structure's, so upstream drops it on corrupted structures.
                    # Targeting the detached prediction there zeroes both the
                    # term and its gradient while keeping the number of
                    # structures the loss is averaged over -- a count DDPLoss
                    # all-reduces, which would otherwise go to zero on a batch
                    # with every structure corrupted.
                    stress_target = torch.where(
                        batch.dens_batch_mask.view(-1, 1),
                        predicted_stress.detach().to(stress_target.dtype),
                        stress_target,
                    )
                stress_loss_value = self.stress_loss(
                    predicted_stress,
                    stress_target,
                    batch.batch,
                )
                total_loss = total_loss + self.stress_loss_coef * stress_loss_value

            dens_loss_value = dens_force_loss_value = None
            if self.dens is not None:
                # Called on every step, corrupted or not: it all-reduces, and a
                # rank that skipped it would hang the ones that did not.
                hybrid, dens_loss_value, dens_force_loss_value = self._dens_hybrid_loss(
                    predicted_forces, batch, dens_active
                )
                total_loss = total_loss + hybrid

        # Backprop. Scale so the accumulated gradient equals the mean over the
        # whole effective batch rather than its sum. zero_grad happens after the
        # optimizer step, not here, so gradients survive across the group.
        # scaler is a no-op passthrough when AMP is disabled.
        self.scaler.scale(total_loss / self.grad_accumulation_steps).backward()

        # Handed to _reduce_and_log, which all-reduces and pops them. Upcast so
        # logging and the cross-rank reduction are not done in fp16.
        metrics["_energy_loss"] = energy_loss_value.float()
        metrics["_force_loss"] = force_loss_value.float()
        if stress_loss_value is not None:
            metrics["_stress_loss"] = stress_loss_value.float()
        if dens_loss_value is not None:
            metrics["_dens_loss"] = dens_loss_value.detach().float()
            metrics["_dens_force_loss"] = dens_force_loss_value.detach().float()
            # _reduce_and_log receives update()'s clean batch, not the corrupted
            # copy, so it needs to be told which atoms' outputs are noise.
            metrics["_dens_noise_mask"] = batch.noise_mask if dens_active else None
        return metrics, output, total_loss.float()

    def _dens_hybrid_loss(self, predicted_forces: torch.Tensor, batch: Batch, active: bool):
        """Upstream's DeNS loss for a corrupted batch; zero on a clean one.

        Ports ``compute_atomwise_denoising_pos_and_force_hybrid_loss``: one L2
        error per atom -- the denoising error ``|pred - noise/std|`` on corrupted
        atoms, the force error ``|pred - F|`` on clean ones -- weighted by
        ``dens.coefficient`` and ``dens.force_coefficient`` respectively and
        averaged over every atom on every rank.

        Why a corrupted batch's clean atoms are not scored by the trainer's own
        force loss. Their labels are the clean structure's forces, but their
        neighbours have moved, so the labels are off by whatever that movement
        changed. An L2 error, whose gradient has unit magnitude per atom, barely
        notices; that is how upstream scores them. A Gaussian NLL does: measured
        on MPTrj with the epoch-70 stress checkpoint, moving 49% of atoms by
        0.025 A raises the clean atoms' force residual 45% but their r^2/sigma^2
        3x, and the NLL's trunk gradient 7.3x -- the random force encoding
        accounts for none of it (atoms unmoved, encoding on: 1.1x). That breaks
        the loss balance on every corrupted step, and it trains the variance
        head to report a label mismatch it cannot observe as uncertainty, which
        is what the AL loop acquires on. So on corrupted steps the variance head
        is left out, and it is calibrated only on labels that match the geometry.

        Returns ``(loss, denoising_mae, force_mae)``: the hybrid term for the
        total loss, and its two parts unweighted for logging (each averaged over
        its own atoms). Counts are all-reduced and clamped, as in
        DDPLoss._ddp_mean except that a step with nothing corrupted anywhere
        gives 0 rather than 0/0.
        """
        dtype = predicted_forces.dtype
        if active:
            mask = batch.noise_mask
            target = torch.where(
                mask.view(-1, 1), batch.noise_vec / self.dens.std, batch.forces
            ).to(dtype)
            per_atom = torch.linalg.vector_norm(predicted_forces - target, dim=-1)
            weight = torch.where(
                mask,
                torch.full_like(per_atom, self.dens.coefficient),
                torch.full_like(per_atom, self.dens.force_coefficient),
            )
            weighted_sum = (per_atom * weight).sum()
            sums = torch.stack([per_atom[mask].sum(), per_atom[~mask].sum()]).detach()
            counts = [per_atom.numel(), int(mask.sum()), int((~mask).sum())]
        else:
            weighted_sum = predicted_forces.new_zeros(())
            sums = predicted_forces.new_zeros(2)
            counts = [0, 0, 0]

        counts = torch.tensor(counts, device=predicted_forces.device, dtype=torch.float)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        counts = counts.clamp(min=1.0)
        loss = weighted_sum * self.world_size / counts[0]
        denoising_mae = sums[0] * self.world_size / counts[1]
        force_mae = sums[1] * self.world_size / counts[2]
        return loss, denoising_mae, force_mae

    @staticmethod
    def _require_stress(output: Dict, batch: Batch) -> torch.Tensor:
        """The predicted stress, with the two ways it can be missing named.

        Both failures are otherwise a bare KeyError/AttributeError from inside
        the loss, minutes into a run.
        """
        predicted_stress = output.get("stress")
        if predicted_stress is None:
            raise ValueError(
                "a stress_loss was configured but the model returned no "
                "stress. The model needs regress_stress=True and an actor that "
                "passes it through (GOLF.GOLF_actor.ActorMVE does)."
            )
        if getattr(batch, "stress", None) is None:
            raise ValueError(
                "a stress_loss was configured but the batch carries no stress "
                "labels. The dataset must be one that stores them (MPTrj does; "
                "see GOLF.data.AseLmdbDataset)."
            )
        return predicted_stress

    def _reduce_and_log(
        self,
        metrics: Dict,
        output: Dict,
        total_loss: torch.Tensor,
        grad_norm: torch.Tensor,
        batch: Batch,
    ) -> Dict[str, float]:
        predicted_energy = output["energy"]
        predicted_forces = output["forces"]
        energy_loss_value = metrics.pop("_energy_loss")
        force_loss_value = metrics.pop("_force_loss")
        stress_loss_value = metrics.pop("_stress_loss", None)
        dens_loss_value = metrics.pop("_dens_loss", None)
        dens_force_loss_value = metrics.pop("_dens_force_loss", None)
        dens_noise_mask = metrics.pop("_dens_noise_mask", None)
        # Atoms whose forces output really is a force prediction. On a DeNS step
        # the rest carry predicted noise, and scoring those against force labels
        # would put a meaningless number into train/force_loss_MAE.
        clean_atoms = None if dens_noise_mask is None else ~dens_noise_mask

        # Distributed metric reduction
        with torch.no_grad():
            energy_mae_value = l1_loss(predicted_energy, batch.energy, reduction="mean")
            if clean_atoms is None:
                force_mae_value = l1_loss(predicted_forces, batch.forces, reduction="mean")
            else:
                force_mae_value = l1_loss(
                    predicted_forces[clean_atoms], batch.forces[clean_atoms], reduction="mean"
                )
            reduced = [
                total_loss,
                energy_loss_value,
                force_loss_value,
                grad_norm,
                energy_mae_value,
                force_mae_value,
            ]
            if stress_loss_value is not None:
                predicted_stress = output["stress"]
                stress_mae_value = l1_loss(
                    predicted_stress,
                    batch.stress.view(predicted_stress.shape),
                    reduction="mean",
                )
                reduced += [stress_loss_value, stress_mae_value]
            if self.dens is not None:
                # Always appended when DeNS is configured, corrupted or not, so
                # every rank all-reduces the same number of tensors.
                dens_active_value = torch.tensor(
                    float(dens_noise_mask is not None), device=self.local_rank
                )
                reduced += [dens_loss_value, dens_force_loss_value, dens_active_value]
            for t in reduced:
                dist.all_reduce(t, op=dist.ReduceOp.SUM)

            # Reduce energy and forces variance
            if "energy_variance" in output.keys():
                # Ensure energy_variance is on the correct device
                # energy_variance = output["energy_variance"].to(self.local_rank)
                energy_variance = output["energy_variance"].mean()
                dist.all_reduce(energy_variance, op=dist.ReduceOp.SUM)
            if "forces_variance" in output.keys():
                # Ensure forces_variance is on the correct device
                # forces_variance = output["forces_variance"].to(self.local_rank)
                fv = output["forces_variance"]
                forces_variance = (fv if clean_atoms is None else fv[clean_atoms]).mean()
                dist.all_reduce(forces_variance, op=dist.ReduceOp.SUM)

            # Reduce Deep Evidential parameters
            if "nu" in output.keys():
                nu_mean = output["nu"].mean()
                dist.all_reduce(nu_mean, op=dist.ReduceOp.SUM)
            if "alpha" in output.keys():
                alpha_mean = output["alpha"].mean()
                dist.all_reduce(alpha_mean, op=dist.ReduceOp.SUM)
            if "beta" in output.keys():
                beta_mean = output["beta"].mean()
                dist.all_reduce(beta_mean, op=dist.ReduceOp.SUM)

        # Log metrics. total_it counts optimizer steps (incremented in update()),
        # so with accumulation it no longer tracks batches seen.
        metrics["Total_training_steps"] = self.total_it
        metrics["train/loss"] = total_loss.item() / self.world_size
        metrics["train/energy_loss"] = energy_loss_value.item() / self.world_size
        metrics["train/energy_loss_MAE"] = energy_mae_value.item() / self.world_size
        metrics["train/force_loss"] = force_loss_value.item() / self.world_size
        metrics["train/force_loss_MAE"] = force_mae_value.item() / self.world_size
        if stress_loss_value is not None:
            metrics["train/stress_loss"] = stress_loss_value.item() / self.world_size
            metrics["train/stress_loss_MAE"] = (
                stress_mae_value.item() / self.world_size
            )
        if self.dens is not None:
            # dens_loss: mean |pred - noise/std| over corrupted atoms, in units
            # of the noise std. dens_force_loss: mean |pred - F| over the clean
            # atoms of corrupted batches, eV/A. Both are 0 on a step where no
            # rank corrupted anything, and dens_active is the fraction of ranks
            # that did -- a running average of either mixes in those zeros, so
            # read them together with dens_active. train/force_loss stays the
            # trainer's own force loss on every step.
            metrics["train/dens_loss"] = dens_loss_value.item() / self.world_size
            metrics["train/dens_force_loss"] = (
                dens_force_loss_value.item() / self.world_size
            )
            metrics["train/dens_active"] = dens_active_value.item() / self.world_size
        metrics["grad_norm"] = grad_norm.item() / self.world_size
        metrics["lr"] = self.optimizer.param_groups[0]["lr"]
        if self.scaler.is_enabled():
            # A scale that keeps collapsing, or a climbing skip count, means the
            # run is overflowing in fp16 rather than training.
            metrics["amp/grad_scale"] = self.scaler.get_scale()
            metrics["amp/skipped_steps"] = self._skipped_steps

        # Log the mean of the predicted variance if it exists
        if "energy_variance" in output.keys():
            metrics["train/energy_variance"] = energy_variance.item() / self.world_size
        if "forces_variance" in output.keys():
            metrics["train/forces_variance"] = forces_variance.item() / self.world_size

        # Log Deep Evidential parameters if they exist
        if "nu" in output.keys():
            metrics["train/nu"] = nu_mean.item() / self.world_size
        if "alpha" in output.keys():
            metrics["train/alpha"] = alpha_mean.item() / self.world_size
        if "beta" in output.keys():
            metrics["train/beta"] = beta_mean.item() / self.world_size
            # Also log computed uncertainties
            alpha_val = output["alpha"].mean()
            beta_val = output["beta"].mean()
            nu_val = output["nu"].mean()
            aleatoric = (beta_val / (alpha_val - 1 + 1e-8)).item()
            epistemic = (beta_val / (nu_val * (alpha_val - 1) + 1e-8)).item()
            metrics["train/aleatoric_uncertainty"] = aleatoric
            metrics["train/epistemic_uncertainty"] = epistemic

        return metrics

    def eval(self, dataloader: Any) -> Dict[str, float]:
        self.nnp.eval()

        # Initialize accumulators for sums we will reduce across ranks
        total_loss_sum = torch.zeros(1, device=self.local_rank)
        energy_loss_sum = torch.zeros(1, device=self.local_rank)
        force_loss_sum = torch.zeros(1, device=self.local_rank)
        stress_loss_sum = torch.zeros(1, device=self.local_rank)
        energy_mae_sum = torch.zeros(1, device=self.local_rank)
        force_mae_sum = torch.zeros(1, device=self.local_rank)
        stress_mae_sum = torch.zeros(1, device=self.local_rank)
        energy_variance_sum = torch.zeros(1, device=self.local_rank)
        forces_variance_sum = torch.zeros(1, device=self.local_rank)
        # Deep Evidential accumulators
        nu_sum = torch.zeros(1, device=self.local_rank)
        alpha_sum = torch.zeros(1, device=self.local_rank)
        beta_sum = torch.zeros(1, device=self.local_rank)
        has_evidential = False

        # RLL accumulators (force calibration). See GOLF/train.py docstring in
        # the RLL block below for the derivation. Only populated when the model
        # emits "forces_variance" (MVE path), otherwise stay at zero and unused.
        rll_log_var_sum = torch.zeros(1, device=self.local_rank)
        rll_log_err_sq_sum = torch.zeros(1, device=self.local_rank)
        rll_err_over_var_sum = torch.zeros(1, device=self.local_rank)
        rll_err_sq_sum = torch.zeros(1, device=self.local_rank)

        # Counters for properly averaging
        #   - total_molecule_count: how many molecules (for energies)
        #   - total_atom_count: how many atoms (for forces)
        total_molecule_count = torch.zeros(1, device=self.local_rank)
        total_atom_count = torch.zeros(1, device=self.local_rank)

        # for batch in dataloader.sample_epoch(epoch=0, shuffle=False):
        for batch in dataloader:
            batch = batch.to(self.local_rank)
            batch_size = batch.batch_size
            num_atoms_this_batch = batch.num_nodes

            output = self.nnp(batch, train=True)
            predicted_energy = output["energy"]
            predicted_forces = output["forces"]

            # Create additional_outputs dict to the loss functions
            additional_energy_outputs = {
                k: v for k, v in output.items() if k in ["energy_variance"]
            }
            # Include MVE variance and Deep Evidential parameters (nu, alpha, beta)
            additional_force_outputs = {
                k: v for k, v in output.items() if k in ["forces_variance", "nu", "alpha", "beta"]
            }

            with torch.no_grad():
                energy_loss = self.energy_loss(
                    predicted_energy,
                    batch.energy,
                    batch.batch,
                    **additional_energy_outputs,
                )
                force_loss = self.force_loss(
                    predicted_forces,
                    batch.forces,
                    batch.batch,
                    **additional_force_outputs,
                )

                # Scale the losses
                energy_loss *= batch_size
                if "Moleculewise" in type(self.force_loss.loss).__name__:
                    force_loss *= batch_size
                elif "Atomwise" in type(self.force_loss.loss).__name__:
                    force_loss *= num_atoms_this_batch
                total_loss = (
                    self.force_loss_coef * force_loss
                    + self.energy_loss_coef * energy_loss
                )

                if self.stress_loss is not None:
                    predicted_stress = self._require_stress(output, batch)
                    target_stress = batch.stress.view(predicted_stress.shape)
                    # Per-structure like the energy loss, so the running sum is
                    # normalised by the molecule count below.
                    stress_loss = (
                        self.stress_loss(predicted_stress, target_stress, batch.batch)
                        * batch_size
                    )
                    total_loss = total_loss + self.stress_loss_coef * stress_loss
                    stress_loss_sum += stress_loss
                    stress_mae_sum += l1_loss(
                        predicted_stress, target_stress, reduction="sum"
                    ) / predicted_stress.shape[-1]

                # Accumulate into global sums
                total_loss_sum += total_loss
                energy_loss_sum += energy_loss
                force_loss_sum += force_loss
                energy_mae_sum += l1_loss(
                    predicted_energy, batch.energy, reduction="sum"
                )
                force_mae_sum += (
                    l1_loss(predicted_forces, batch.forces, reduction="sum") / 3
                )  # divide by 3 acount for 3D forces

                # Reduce energy and forces variance
                if "energy_variance" in output.keys():
                    # Ensure energy_variance is on the correct device
                    # energy_variance = output["energy_variance"].to(self.local_rank)
                    energy_variance = output["energy_variance"].mean()
                    energy_variance_sum += energy_variance
                if "forces_variance" in output.keys():
                    # Ensure forces_variance is on the correct device
                    # forces_variance = output["forces_variance"].to(self.local_rank)
                    forces_variance = output["forces_variance"].mean()
                    forces_variance_sum += forces_variance

                    # RLL running sums (per-atom). Δy²(A) = ‖f_pred − f_true‖²
                    # and σ²(A) = forces_variance[A] are the same quantities
                    # NLLLossMVE uses in GOLF/models/losses.py:191-193, so the
                    # resulting RLL is directly comparable to eval/force_loss.
                    atom_err_sq = (
                        (predicted_forces - batch.forces).pow(2).sum(dim=1)
                    )  # [num_atoms]
                    atom_var = torch.clamp(output["forces_variance"], min=1e-8)
                    atom_err_sq_clamped = torch.clamp(atom_err_sq, min=1e-8)
                    rll_log_var_sum += torch.log(atom_var).sum()
                    rll_log_err_sq_sum += torch.log(atom_err_sq_clamped).sum()
                    rll_err_over_var_sum += (atom_err_sq / atom_var).sum()
                    rll_err_sq_sum += atom_err_sq.sum()

                # Accumulate Deep Evidential parameters
                if "nu" in output.keys():
                    has_evidential = True
                    nu_sum += output["nu"].mean()
                    alpha_sum += output["alpha"].mean()
                    beta_sum += output["beta"].mean()

            # Update the counts
            total_molecule_count += batch_size
            total_atom_count += num_atoms_this_batch

        # Use DDP all_reduce to aggregate across ranks
        for tensor in [
            total_loss_sum,
            energy_loss_sum,
            force_loss_sum,
            stress_loss_sum,
            energy_mae_sum,
            force_mae_sum,
            stress_mae_sum,
            total_molecule_count,
            total_atom_count,
        ]:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

        metrics = {}

        # Reduce energy and forces variance if exists
        if "energy_variance" in output.keys():
            dist.all_reduce(energy_variance_sum, op=dist.ReduceOp.SUM)
            # Average MAEs
            avg_energy_variance = energy_variance_sum.item() / total_molecule_count
            metrics.update({"eval/energy_variance": avg_energy_variance.item()})
        if "forces_variance" in output.keys():
            dist.all_reduce(forces_variance_sum, op=dist.ReduceOp.SUM)
            avg_force_variance = forces_variance_sum.item() / total_atom_count
            metrics.update({"eval/force_variance": avg_force_variance.item()})

            # Relative log-likelihood (Rasmussen & Williams style, normalized).
            # RLL = 100% * [ΣNLL(σ) − ΣNLL(RMSE)] / [ΣNLL(|Δy|) − ΣNLL(RMSE)].
            # Expanded with Σ Δy²(A) = N·MSE and dropping the 0.5·log(2π)
            # constants (they cancel in num/den), the metric reduces to five
            # globally-summed scalars already accumulated above.
            for t in (
                rll_log_var_sum,
                rll_log_err_sq_sum,
                rll_err_over_var_sum,
                rll_err_sq_sum,
            ):
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
            N = total_atom_count  # already all_reduced above
            mse = rll_err_sq_sum / N
            log_mse = torch.log(torch.clamp(mse, min=1e-8))
            numerator = (
                0.5 * rll_log_var_sum
                - 0.5 * N * log_mse
                + 0.5 * rll_err_over_var_sum
                - 0.5 * N
            )
            denominator = 0.5 * rll_log_err_sq_sum - 0.5 * N * log_mse
            rll = 100.0 * numerator / denominator
            metrics.update({"eval/force_rll": rll.item()})

        total_molecule_count = total_molecule_count.item()
        total_atom_count = total_atom_count.item()

        # Average losses
        avg_loss = total_loss_sum.item() / total_molecule_count
        avg_energy_loss = energy_loss_sum.item() / total_molecule_count
        if (
            "Moleculewise" in type(self.force_loss.loss).__name__
            or "NLL" in type(self.force_loss.loss).__name__
        ):
            avg_force_loss = force_loss_sum.item() / total_molecule_count
        elif "Atomwise" in type(self.force_loss.loss).__name__:
            avg_force_loss = force_loss_sum.item() / total_atom_count

        # Average MAEs
        avg_energy_mae = energy_mae_sum.item() / total_molecule_count
        avg_force_mae = force_mae_sum.item() / total_atom_count

        metrics.update(
            {
                "eval/loss": avg_loss,
                "eval/energy_loss": avg_energy_loss,
                "eval/energy_mae": avg_energy_mae,
                "eval/force_loss": avg_force_loss,
                "eval/force_mae": avg_force_mae,
            }
        )

        if self.stress_loss is not None:
            metrics.update(
                {
                    "eval/stress_loss": stress_loss_sum.item() / total_molecule_count,
                    "eval/stress_mae": stress_mae_sum.item() / total_molecule_count,
                }
            )

        # Log Deep Evidential parameters if they exist
        if has_evidential:
            num_batches = len(dataloader)
            avg_nu = nu_sum.item() / num_batches
            avg_alpha = alpha_sum.item() / num_batches
            avg_beta = beta_sum.item() / num_batches
            metrics["eval/nu"] = avg_nu
            metrics["eval/alpha"] = avg_alpha
            metrics["eval/beta"] = avg_beta
            # Compute uncertainties
            aleatoric = avg_beta / (avg_alpha - 1 + 1e-8)
            epistemic = avg_beta / (avg_nu * (avg_alpha - 1) + 1e-8)
            metrics["eval/aleatoric_uncertainty"] = aleatoric
            metrics["eval/epistemic_uncertainty"] = epistemic

        self.nnp.train()
        return metrics

    def save(self, filename: str) -> None:
        self.light_save(filename)
        torch.save(self.optimizer.state_dict(), f"{filename}_optimizer")
        torch.save(self.lr_scheduler.state_dict(), f"{filename}_lr_scheduler")
        if self.scaler.is_enabled():
            # Resuming with a reset scale forces the scaler to re-discover it,
            # which throws away a few steps to overflow.
            torch.save(self.scaler.state_dict(), f"{filename}_grad_scaler")

    def light_save(self, filename: str) -> None:
        torch.save(self.nnp.module.state_dict(), f"{filename}_nnp")

    def load(self, filename: str) -> None:
        self.optimizer.load_state_dict(
            torch.load(f"{filename}_optimizer", map_location=f"cuda:{self.local_rank}")
        )
        self.lr_scheduler.load_state_dict(
            torch.load(
                f"{filename}_lr_scheduler", map_location=f"cuda:{self.local_rank}"
            )
        )
        # Written only by AMP runs; absent for checkpoints saved without it.
        scaler_path = f"{filename}_grad_scaler"
        if self.scaler.is_enabled() and os.path.exists(scaler_path):
            self.scaler.load_state_dict(
                torch.load(scaler_path, map_location=f"cuda:{self.local_rank}")
            )
        # Capturable gradient requirement for certain GPUs and HPC setups
        self.optimizer.param_groups[0]["capturable"] = True


class GOLFEnsambleTrainer:
    """
    A trainer class for Distributed Data Parallel (DDP) training of
    a policy model that predicts molecular energy and forces.
    """

    def __init__(
        self,
        nnp: nn.Module,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        energy_loss: torch.nn.Module,
        force_loss: torch.nn.Module,
        energy_loss_coef: float,
        force_loss_coef: float,
        batch_size: int,
        clip_value: float,
        onecycle_steps_per_epoch: Optional[int] = None,
        onecycle_epochs: Optional[int] = None,
        resettable_steps_per_cycle: Optional[int] = None,
    ) -> None:
        """
        Args:
            nnp (nn.Module): Encapsulates the neural network model
            optimizer (torch.optim.Optimizer): Optimizer for the model
            lr_scheduler (torch.optim.lr_scheduler.LRScheduler): Learning rate scheduler
            energy_loss (torch.nn.Module): Energy loss function
            force_loss (torch.nn.Module): Force loss function
            energy_loss_coef (float): Coefficient for energy loss
            force_loss_coef (float): Coefficient for force loss
            batch_size (int): Batch size for training
            clip_value (float): Value to clip gradients
            resettable_steps_per_cycle (int, optional): Steps per cycle for resettable schedulers
        """
        self.nnp = nnp  # EnsembleOfActors
        self.devices = nnp.devices
        for device in self.devices:
            if not torch.cuda.is_available() or device >= torch.cuda.device_count():
                raise RuntimeError(f"Device {device} is not available")

        self.optimizers = [optimizer(params=nnp.parameters()) for nnp in self.nnp.nnp]

        # Construct scheduler based on type
        if lr_scheduler.func is torch.optim.lr_scheduler.OneCycleLR:
            assert onecycle_steps_per_epoch and onecycle_epochs, (
                "OneCycleLR requires steps_per_epoch and epochs"
            )
            self.lr_schedulers = [
                lr_scheduler(
                    optim,
                    steps_per_epoch=onecycle_steps_per_epoch,
                    epochs=onecycle_epochs,
                )
                for optim in self.optimizers
            ]
        elif is_resettable_scheduler_class(lr_scheduler.func):
            assert resettable_steps_per_cycle, (
                f"{lr_scheduler.func.__name__} requires resettable_steps_per_cycle"
            )
            self.lr_schedulers = [
                lr_scheduler(optim, steps_per_cycle=resettable_steps_per_cycle)
                for optim in self.optimizers
            ]
        else:
            self.lr_schedulers = [lr_scheduler(optim) for optim in self.optimizers]

        self.energy_loss = energy_loss
        self.force_loss = force_loss
        self.energy_loss_coef = energy_loss_coef
        self.force_loss_coef = force_loss_coef
        self.batch_size = batch_size
        self.clip_value = clip_value
        self.total_it = 0

    def _is_per_batch_scheduler(self) -> bool:
        """Check if scheduler should be stepped per-batch (not per-epoch)."""
        return isinstance(
            self.lr_schedulers[0], torch.optim.lr_scheduler.OneCycleLR
        ) or is_resettable_scheduler(self.lr_schedulers[0])

    def step_scheduler(self, metrics: Dict = None) -> None:
        """Step the LR schedulers (called once per epoch). Per-batch schedulers are stepped in update()."""
        if self._is_per_batch_scheduler():
            return
        if isinstance(
            self.lr_schedulers[0], torch.optim.lr_scheduler.ReduceLROnPlateau
        ):
            for scheduler, metric in zip(
                self.lr_schedulers, metrics.get("eval/losses")
            ):
                scheduler.step(metric)
        else:
            for scheduler in self.lr_schedulers:
                scheduler.step()

    def reset_for_new_cycle(
        self, steps_per_cycle: int = None, reset_optimizer: bool = False
    ) -> None:
        """Reset schedulers and optionally optimizers for a new data collection cycle."""
        if reset_optimizer:
            for optimizer in self.optimizers:
                for group in optimizer.param_groups:
                    for p in group["params"]:
                        optimizer.state[p] = {}
            print("[GOLFEnsambleTrainer] Reset optimizer states")

        if self.lr_schedulers and is_resettable_scheduler(self.lr_schedulers[0]):
            for scheduler in self.lr_schedulers:
                scheduler.reset(steps_per_cycle=steps_per_cycle)
            print(
                f"[GOLFEnsambleTrainer] Reset schedulers. LR: {self.optimizers[0].param_groups[0]['lr']:.2e}"
            )

    def _update_single_model(
        self, model_id, model, optimizer, batch_gpu, output, train=True
    ):
        """Function for updating a single model"""
        device = self.devices[model_id]

        # Get predictions for this model
        predicted_energy = output["energy"][model_id].to(device)
        predicted_forces = output["forces"][model_id].to(device)

        # Create additional_outputs dict by excluding energy and forces
        additional_outputs = {}
        for key, value in output.items():
            if key not in ["energy", "forces"]:
                if isinstance(value, list) and model_id < len(value):
                    additional_outputs[key] = value[model_id].to(device)
                elif isinstance(value, torch.Tensor) and model_id < value.size(0):
                    additional_outputs[key] = value[model_id].to(device)

        # Compute losses
        energy_loss_value = self.energy_loss(predicted_energy, batch_gpu.energy)
        force_loss_value = self.force_loss(
            predicted_forces, batch_gpu.forces, batch_gpu.batch, **additional_outputs
        )

        total_loss = (
            self.force_loss_coef * force_loss_value
            + self.energy_loss_coef * energy_loss_value
        )

        # Backprop
        optimizer.zero_grad()
        total_loss.backward()

        # Clip gradients
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), self.clip_value)

        # Update
        optimizer.step()

        # Per-batch scheduler step (each model steps its own scheduler)
        if self._is_per_batch_scheduler():
            self.lr_schedulers[model_id].step()

        # Calculate metrics
        with torch.no_grad():
            energy_mae_value = l1_loss(
                predicted_energy, batch_gpu.energy, reduction="mean"
            )
            force_mae_value = l1_loss(
                predicted_forces, batch_gpu.forces, reduction="mean"
            )

        metrics = {
            "train/loss": total_loss.item(),
            "train/energy_loss": energy_loss_value.item(),
            "train/energy_loss_MAE": energy_mae_value.item(),
            "train/force_loss": force_loss_value.item(),
            "train/force_loss_MAE": force_mae_value.item(),
            "grad_norm": grad_norm.item(),
            "lr": optimizer.param_groups[0]["lr"],
        }

        # Add additional output metrics
        for key in additional_outputs:
            if hasattr(additional_outputs[key], "item"):
                metrics[f"train/{key}"] = additional_outputs[key].item()

        return metrics

    def update(self, batch: Batch) -> Dict[str, float]:
        for nnp in self.nnp.nnp:
            nnp.train()

        # Create GPU batches for each device to avoid errors in async calls
        gpu_batches = {}
        for device in set(self.devices):
            gpu_batches[device] = batch.clone().to(device)

        # Forward pass (already parallelized in EnsembleOfActors)
        output = self.nnp(batch, train=True)

        # Use ThreadPoolExecutor for parallel backpropagation
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(self.nnp.nnp)) as executor:
            futures = [
                executor.submit(
                    self._update_single_model,
                    model_id,
                    model,
                    self.optimizers[model_id],
                    gpu_batches[device],
                    output,
                    True,
                )
                for model_id, (model, device) in enumerate(
                    zip(self.nnp.nnp, self.devices)
                )
            ]
            results = [f.result() for f in futures]  # Block and collect results

        # Increase iteration count
        self.total_it += 1

        # Aggregate metrics from all models
        metrics = {}
        metrics["Total_training_steps"] = self.total_it

        # Average metrics across all models
        for key in [
            "train/loss",
            "train/energy_loss",
            "train/energy_loss_MAE",
            "train/force_loss",
            "train/force_loss_MAE",
            "grad_norm",
            "lr",
        ]:
            metrics[key] = float(np.mean([result[key] for result in results]))
            for id in range(len(results)):
                metrics[f"model{id + 1}/" + key] = results[id][key]

        return metrics

    def _eval_single_model(self, model_id, model, batch_gpu, output):
        """Function for evaluating a single model"""
        device = self.devices[model_id]
        num_atoms_this_batch = batch_gpu.num_nodes

        # Get predictions for this model
        predicted_energy = output["energy"][model_id].to(device)
        predicted_forces = output["forces"][model_id].to(device)

        # Create additional_outputs dict by excluding energy and forces
        additional_outputs = {}
        for key, value in output.items():
            if key not in ["energy", "forces"]:
                if isinstance(value, list) and model_id < len(value):
                    additional_outputs[key] = value[model_id].to(device)
                elif isinstance(value, torch.Tensor) and model_id < value.size(0):
                    additional_outputs[key] = value[model_id].to(device)

        with torch.no_grad():
            energy_loss_value = self.energy_loss(predicted_energy, batch_gpu.energy)
            force_loss_value = self.force_loss(
                predicted_forces,
                batch_gpu.forces,
                batch_gpu.batch,
                **additional_outputs,
            )

            # Scale the losses
            energy_loss_value *= len(batch_gpu)
            if "Moleculewise" in type(self.force_loss.loss).__name__:
                force_loss_value *= len(batch_gpu)
            elif "Atomwise" in type(self.force_loss.loss).__name__:
                force_loss_value *= num_atoms_this_batch
            total_loss_value = (
                self.force_loss_coef * force_loss_value
                + self.energy_loss_coef * energy_loss_value
            )

            energy_mae = l1_loss(predicted_energy, batch_gpu.energy, reduction="sum")
            force_mae = l1_loss(predicted_forces, batch_gpu.forces, reduction="sum") / 3

        return {
            "total_loss": total_loss_value,
            "energy_loss": energy_loss_value,
            "force_loss": force_loss_value,
            "energy_mae": energy_mae,
            "force_mae": force_mae,
            "molecule_count": len(batch_gpu),
            "atom_count": num_atoms_this_batch,
        }

    def eval(self, dataloader: Any) -> Dict[str, float]:
        for nnp in self.nnp.nnp:
            nnp.eval()

        # Initialize accumulators for sums across all models
        total_loss_sum = np.zeros(len(self.devices))
        energy_loss_sum = np.zeros(len(self.devices))
        force_loss_sum = np.zeros(len(self.devices))
        energy_mae_sum = np.zeros(len(self.devices))
        force_mae_sum = np.zeros(len(self.devices))
        total_molecule_count = np.zeros(len(self.devices))
        total_atom_count = np.zeros(len(self.devices))

        # for batch in dataloader.sample_epoch(epoch=0, shuffle=False):
        for batch in dataloader:
            # Create GPU batches for each device to avoid errors in async calls
            gpu_batches = {}
            for device in set(self.devices):
                gpu_batches[device] = batch.clone().to(device)

            # Forward pass (already parallelized in EnsembleOfActors)
            output = self.nnp(batch, train=True)

            # Use ThreadPoolExecutor for parallel evaluation
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=len(self.nnp.nnp)) as executor:
                futures = [
                    executor.submit(
                        self._eval_single_model,
                        model_id,
                        model,
                        gpu_batches[device],
                        output,
                    )
                    for model_id, (model, device) in enumerate(
                        zip(self.nnp.nnp, self.devices)
                    )
                ]
                results = [f.result() for f in futures]  # Block and collect results

            # Accumulate results for each model
            for model_id, result in enumerate(results):
                total_loss_sum[model_id] += result["total_loss"].item()
                energy_loss_sum[model_id] += result["energy_loss"].item()
                force_loss_sum[model_id] += result["force_loss"].item()
                energy_mae_sum[model_id] += result["energy_mae"].item()
                force_mae_sum[model_id] += result["force_mae"].item()
                total_molecule_count[model_id] += result["molecule_count"]
                total_atom_count[model_id] += result["atom_count"]

        # Average losses across all models
        avg_loss = float((total_loss_sum / total_molecule_count).mean())
        avg_energy_loss = float((energy_loss_sum / total_molecule_count).mean())
        if "Moleculewise" in type(self.force_loss.loss).__name__:
            force_losses = force_loss_sum / total_molecule_count
        elif "Atomwise" in type(self.force_loss.loss).__name__:
            force_losses = force_loss_sum / total_atom_count
        avg_force_loss = float(force_losses.mean())

        # Average MAEs across all models
        avg_energy_mae = float((energy_mae_sum / total_molecule_count).mean())
        avg_force_mae = float((force_mae_sum / total_atom_count).mean())

        metrics = {
            "eval/loss": avg_loss,
            "eval/energy_loss": avg_energy_loss,
            "eval/energy_mae": avg_energy_mae,
            "eval/force_loss": avg_force_loss,
            "eval/force_mae": avg_force_mae,
            "eval/losses": total_loss_sum / total_molecule_count,
        }

        for id in range(len(results)):
            metrics[f"model{id + 1}/eval/loss"] = float(
                total_loss_sum[id] / total_molecule_count[id]
            )
            metrics[f"model{id + 1}/eval/energy_loss"] = float(
                energy_loss_sum[id] / total_molecule_count[id]
            )
            metrics[f"model{id + 1}/eval/energy_mae"] = float(
                energy_mae_sum[id] / total_molecule_count[id]
            )
            metrics[f"model{id + 1}/eval/force_loss"] = float(force_losses[id])
            metrics[f"model{id + 1}/eval/force_mae"] = float(
                force_mae_sum[id] / total_atom_count[id]
            )

        for nnp in self.nnp.nnp:
            nnp.train()
        return metrics

    def _save(self, id: int, filename: str) -> None:
        self._light_save(id, filename)
        torch.save(self.optimizers[id].state_dict(), f"{filename}_optimizer_{id + 1}")
        torch.save(
            self.lr_schedulers[id].state_dict(), f"{filename}_lr_scheduler_{id + 1}"
        )

    def save(self, filename: str) -> None:
        for i in range(len(self.devices)):
            self._save(i, filename + f"_{i + 1}")

    def _light_save(self, id: int, filename: str) -> None:
        os.makedirs(f"model_{id + 1}", exist_ok=True)
        torch.save(self.nnp.nnp[id].state_dict(), f"{filename}_nnp_{id + 1}")

    def light_save(self, filename: str) -> None:
        for i in range(len(self.devices)):
            self._light_save(i, filename)

    def _load(self, id: int, filename: str) -> None:
        self.light_load(id, filename)
        self.optimizers[id].load_state_dict(
            torch.load(f"{filename}_optimizer", map_location=f"cuda:{self.devices[id]}")
        )
        self.lr_schedulers[id].load_state_dict(
            torch.load(
                f"{filename}_lr_scheduler", map_location=f"cuda:{self.devices[id]}"
            )
        )
        # Capturable gradient requirement for certain GPUs and HPC setups
        self.optimizers[id].param_groups[0]["capturable"] = True

    def load(self, filenames: List[str]) -> None:
        for id, filename in enumerate(filenames):
            self._load(id, filename)

    def _light_load(self, id: int, filename: str) -> None:
        load_checkpoint_with_remapping(
            self.nnp[id], filename, map_location=f"cuda:{self.devices[id]}"
        )

    def light_load(self, filenames: List[str]) -> None:
        for id, filename in enumerate(filenames):
            self._light_load(id, filename)


def _remap_metric_keys(
    metrics: dict[str, float],
    prefix_map: dict[str, str] | None,
) -> dict[str, float]:
    """Replace metric-key prefixes according to *prefix_map*.

    Example: ``{"train/": "baseline_train/", "eval/": "baseline_eval/"}``
    will turn ``"train/loss"`` into ``"baseline_train/loss"``.
    If *prefix_map* is ``None`` the original dict is returned unchanged.
    """
    if not prefix_map:
        return metrics
    remapped: dict[str, float] = {}
    for key, value in metrics.items():
        new_key = key
        for old_prefix, new_prefix in prefix_map.items():
            if key.startswith(old_prefix):
                new_key = new_prefix + key[len(old_prefix):]
                break
        remapped[new_key] = value
    return remapped


def update_model(
    trainer: GOLFTrainer,
    train_dataloader: DataLoader,
    eval_dataloader: DataLoader,
    logger: Logger,
    iteration: int,
    surrogate_oracle: Optional[NeuralOracle | RdkitOracle],
    max_epochs: int,
    num_epochs: int,
    reset_optimizer: bool = False,
    metric_prefix: dict[str, str] | None = None,
) -> dict[str, float]:
    """Update the model using batches from the replay buffer.

    Args:
        trainer: Trainer containing policy and optimization logic.
        train_dataloader: Dataloader for training data.
        eval_dataloader: Dataloader for evaluation data.
        logger: Logger for tracking metrics and progress.
        iteration: Current training iteration.
        max_epochs: The total number of epochs to be performed (for display).
        num_epochs: Number of epochs to train in this update.
        reset_optimizer: If True, reset optimizer state at the start of each cycle.
        metric_prefix: Optional dict mapping old key prefixes to new ones,
            e.g. ``{"train/": "baseline_train/", "eval/": "baseline_eval/"}``.

    Returns:
        Training metrics including loss values, evaluation metrics, and timing information.
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    metrics: dict[str, float] = {}

    # Reset scheduler (no-op for non-resettable) and optionally optimizer
    trainer.reset_for_new_cycle(
        steps_per_cycle=num_epochs * len(train_dataloader),
        reset_optimizer=reset_optimizer,
    )

    if local_rank == 0:
        epoch_start = (iteration - 1) * num_epochs + 1
        epoch_end = iteration * num_epochs
        print(
            f"[update_model] Training Epochs [{epoch_start}-{epoch_end}]/{max_epochs}"
        )

    for epoch in range(num_epochs):
        samples_processed_local = 0
        epoch_start = time.perf_counter()

        if local_rank == 0:
            print(f"  - Starting epoch {epoch + 1}/{num_epochs}")

        num_batches = len(train_dataloader)
        for batch_index, batch in enumerate(train_dataloader):
            # start = time.perf_counter()

            samples_processed_local += batch.batch_size
            batch_metrics = trainer.update(batch)
            if local_rank == 0:
                logger.log_dict(_remap_metric_keys(batch_metrics, metric_prefix))
                if (batch_index + 1) % max(1, num_batches // 5) == 0:
                    # Print progress every ~20% of the epoch
                    print(f"    * Processed batch {batch_index + 1}/{num_batches}")

            # print(f'One batch proccess time: {time.perf_counter() - start}')

        # Update the neural oracle after every epoch
        if surrogate_oracle is not None and isinstance(surrogate_oracle, NeuralOracle):
            surrogate_oracle.update_model(trainer.nnp)

        total_time = time.perf_counter() - epoch_start

        # Log FPS
        if dist.is_available() and dist.is_initialized():
            samples_tensor = torch.tensor(
                samples_processed_local, dtype=torch.long, device=local_rank
            )
            dist.all_reduce(samples_tensor, op=dist.ReduceOp.SUM)
            samples_processed_global = samples_tensor.item()
        else:
            samples_processed_global = samples_processed_local

        # Evaluate on the eval_dataloader once per epoch
        eval_metrics = trainer.eval(eval_dataloader)
        trainer.step_scheduler(metrics=eval_metrics)
        if local_rank == 0:
            metrics["train/FPS"] = samples_processed_global / total_time
            metrics["epoch"] = (iteration - 1) * num_epochs + epoch + 1
            metrics.update(eval_metrics)
            remapped = _remap_metric_keys(metrics, metric_prefix)
            logger.log_dict(remapped)
            print(f"  - Finished epoch {epoch + 1}/{num_epochs}, metrics:")

            # Create a JSON-serializable copy for printing
            json_metrics = {}
            for key, value in remapped.items():
                if isinstance(value, torch.Tensor) or isinstance(value, np.ndarray):
                    json_metrics[key] = value.tolist()
                else:
                    json_metrics[key] = value

            print(json.dumps(json_metrics, indent=2))

    return metrics


def save_checkpoint(
    experiment_folder: str,
    iteration: int,
    trainer: GOLFTrainer,
    dataset: GOLFDataset | None,
    neural_oracle: Optional[torch.nn.Module] = None,
    light_save: bool = False,
    phase_prefix: str = "",
) -> None:
    """
    Save a checkpoint of the current training state.

    Args:
        experiment_folder: Path to the experiment folder
        iteration: Current training iteration number
        trainer: The GOLF trainer object
        dataset: Optional active learning dataset to save
        neural_oracle: Optional neural oracle model to save
        light_save: If True, only saves a lightweight checkpoint with model weights.
                   If False, saves full checkpoint including replay buffer and oracle.
        phase_prefix: Optional prefix for checkpoint filenames, e.g. ``"baseline_"``
                     or ``"al_"``.  Keeps Phase 1 and Phase 2 checkpoints separate.
    """
    save_type = "light" if light_save else "full"
    checkpoint_path = (
        f"{experiment_folder}/{phase_prefix}{save_type}_cp_epoch_{iteration}"
    )

    if light_save:
        trainer.light_save(checkpoint_path)
        return

    # Remove previous full checkpoints for this phase
    for cp_file in glob.glob(f"{experiment_folder}/{phase_prefix}full_cp_epoch_*"):
        os.remove(cp_file)

    # Save model and optimizer state
    trainer.save(checkpoint_path)

    # Save neural oracle if provided
    if neural_oracle is not None:
        torch.save(neural_oracle.state_dict(), f"{checkpoint_path}_neural_oracle")

    # Save replay buffer if provided
    if dataset is not None:
        with open(f"{checkpoint_path}_dataset", "wb") as f:
            dataset.save(f)
