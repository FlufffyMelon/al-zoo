"""
Custom learning rate schedulers for GOLF training with cyclic resets.

These schedulers are designed for finetuning scenarios where:
1. The model is updated every `num_epochs_per_update` epochs (a "cycle")
2. New data is collected after each cycle
3. LR should reset at the beginning of each cycle
4. Per-step (per-batch) LR updates are preferred for smooth training
"""

import math
import torch
from torch.optim.lr_scheduler import LRScheduler


class _BaseResettableScheduler(LRScheduler):
    """Base class for resettable per-step schedulers with warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        warmup_lr: float = 1e-8,
        warmup_fraction: float = 0.1,
        steps_per_cycle: int = 100,
        last_epoch: int = -1,
    ):
        self.base_lr = base_lr
        self.warmup_lr = warmup_lr
        self.warmup_fraction = warmup_fraction
        self.steps_per_cycle = steps_per_cycle
        self.warmup_steps = int(warmup_fraction * steps_per_cycle)
        self.current_step = 0
        super().__init__(optimizer, last_epoch)

    def _compute_lr(self) -> float:
        """Compute LR for current step. Override in subclasses."""
        raise NotImplementedError

    def get_lr(self):
        return [self._compute_lr() for _ in self.optimizer.param_groups]

    def step(self, epoch=None):
        self.current_step = min(self.current_step + 1, self.steps_per_cycle)
        lrs = self.get_lr()
        for param_group, lr in zip(self.optimizer.param_groups, lrs):
            param_group["lr"] = lr
        self._last_lr = lrs

    def reset(self, steps_per_cycle: int = None):
        """Reset scheduler to the beginning of a new cycle."""
        if steps_per_cycle is not None:
            self.steps_per_cycle = steps_per_cycle
            self.warmup_steps = int(self.warmup_fraction * steps_per_cycle)
        self.current_step = 0
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.warmup_lr
        self._last_lr = [self.warmup_lr] * len(self.optimizer.param_groups)

    def state_dict(self):
        return {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("optimizer", "_step_count")
        }

    def load_state_dict(self, state_dict):
        self.__dict__.update(state_dict)


class WarmupCosineSchedulerWithRestart(_BaseResettableScheduler):
    """
    Per-step scheduler: warmup + cosine decay, resets every cycle.

    Args:
        optimizer: Wrapped optimizer
        base_lr: Maximum LR (reached after warmup)
        min_lr: Minimum LR (at end of cosine decay)
        warmup_lr: Starting LR for warmup phase
        warmup_fraction: Fraction of cycle for warmup (0.0 to 1.0)
        steps_per_cycle: Total steps in one cycle
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        min_lr: float = 1e-7,
        warmup_lr: float = 1e-8,
        warmup_fraction: float = 0.1,
        steps_per_cycle: int = 100,
        last_epoch: int = -1,
    ):
        self.min_lr = min_lr
        super().__init__(
            optimizer, base_lr, warmup_lr, warmup_fraction, steps_per_cycle, last_epoch
        )
        self.decay_steps = steps_per_cycle - self.warmup_steps

    def reset(self, steps_per_cycle: int = None):
        super().reset(steps_per_cycle)
        if steps_per_cycle is not None:
            self.decay_steps = self.steps_per_cycle - self.warmup_steps

    def _compute_lr(self) -> float:
        if self.current_step < self.warmup_steps:
            # Linear warmup
            if self.warmup_steps > 0:
                return self.warmup_lr + (self.base_lr - self.warmup_lr) * (
                    self.current_step / self.warmup_steps
                )
            return self.base_lr
        # Cosine decay
        if self.decay_steps > 0:
            progress = (self.current_step - self.warmup_steps) / self.decay_steps
            return self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (
                1 + math.cos(math.pi * progress)
            )
        return self.base_lr


class WarmupConstantSchedulerWithRestart(_BaseResettableScheduler):
    """
    Per-step scheduler: warmup + constant LR, resets every cycle.

    Args:
        optimizer: Wrapped optimizer
        base_lr: Target LR (reached after warmup and maintained)
        warmup_lr: Starting LR for warmup phase
        warmup_fraction: Fraction of cycle for warmup (0.0 to 1.0)
        steps_per_cycle: Total steps in one cycle
    """

    def _compute_lr(self) -> float:
        if self.current_step < self.warmup_steps and self.warmup_steps > 0:
            return self.warmup_lr + (self.base_lr - self.warmup_lr) * (
                self.current_step / self.warmup_steps
            )
        return self.base_lr


# Tuple of resettable scheduler classes (for isinstance and func checks)
RESETTABLE_SCHEDULERS = (
    WarmupCosineSchedulerWithRestart,
    WarmupConstantSchedulerWithRestart,
)


def is_resettable_scheduler(scheduler) -> bool:
    """Check if a scheduler instance supports reset()."""
    return isinstance(scheduler, RESETTABLE_SCHEDULERS)


def is_resettable_scheduler_class(cls) -> bool:
    """Check if a class is a resettable scheduler type."""
    return cls in RESETTABLE_SCHEDULERS
