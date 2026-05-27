from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import numpy as np


class ThresholdStrategy(ABC):
    """Base class for uncertainty threshold strategies.

    Subclasses implement ``fit`` (learn thresholds from calibration data)
    and ``should_flag`` / ``should_flag_batch`` (decide at inference time).
    """

    @abstractmethod
    def fit(
        self,
        scores: np.ndarray,
        steps: np.ndarray,
        trajectory_ids: np.ndarray,
    ) -> None:
        """Compute thresholds from calibration data.

        Args:
            scores: (N,) uncertainty score per state.
            steps: (N,) absolute optimisation step per state.
            trajectory_ids: (N,) trajectory id per state.
        """

    @abstractmethod
    def should_flag(self, score: float, step: int) -> bool:
        """Return ``True`` if a single state should be flagged."""

    @abstractmethod
    def should_flag_batch(self, scores: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """Vectorised version.  Returns boolean mask ``(N,)``."""

    def state_dict(self) -> Dict:
        """Serialise fitted state for checkpointing."""
        return {}

    def load_state_dict(self, d: Dict) -> None:
        """Restore fitted state from a checkpoint."""


class FixedThreshold(ThresholdStrategy):
    """Preset scalar threshold — ``fit`` is a no-op.

    Equivalent to the old ``uncertainty_thresh`` parameter: flags states
    whose score exceeds *threshold*.  Useful as a default when no
    calibration data is available yet.
    """

    def __init__(self, threshold: float = 0.0):
        self.threshold = threshold

    def fit(self, scores, steps, trajectory_ids):
        pass

    def should_flag(self, score, step):
        return score > self.threshold

    def should_flag_batch(self, scores, steps):
        return np.asarray(scores) > self.threshold

    def state_dict(self):
        return {"threshold": self.threshold}

    def load_state_dict(self, d):
        self.threshold = d["threshold"]


class GlobalQuantileThreshold(ThresholdStrategy):
    """Single threshold = quantile over all calibration scores."""

    def __init__(self, quantile: float = 0.95):
        self.quantile = quantile
        self.threshold: float = float("inf")

    def fit(self, scores, steps, trajectory_ids):
        self.threshold = float(np.quantile(scores, self.quantile))

    def should_flag(self, score, step):
        return score > self.threshold

    def should_flag_batch(self, scores, steps):
        return np.asarray(scores) > self.threshold

    def state_dict(self):
        return {"quantile": self.quantile, "threshold": self.threshold}

    def load_state_dict(self, d):
        self.quantile = d["quantile"]
        self.threshold = d["threshold"]


class TrajectoryMaxQuantileThreshold(ThresholdStrategy):
    """Threshold = quantile over per-trajectory maximum scores.

    This mirrors the behaviour of the existing
    ``calibrate_neural_oracle_threshold`` function.
    """

    def __init__(self, quantile: float = 0.95):
        self.quantile = quantile
        self.threshold: float = float("inf")

    def fit(self, scores, steps, trajectory_ids):
        scores = np.asarray(scores, dtype=float)
        tids = np.asarray(trajectory_ids)
        maxes = []
        for tid in np.unique(tids):
            maxes.append(float(scores[tids == tid].max()))
        self.threshold = float(np.quantile(maxes, self.quantile))

    def should_flag(self, score, step):
        return score > self.threshold

    def should_flag_batch(self, scores, steps):
        return np.asarray(scores) > self.threshold

    def state_dict(self):
        return {"quantile": self.quantile, "threshold": self.threshold}

    def load_state_dict(self, d):
        self.quantile = d["quantile"]
        self.threshold = d["threshold"]


class StepDependentQuantileThreshold(ThresholdStrategy):
    """Different thresholds per step bin.

    At decision time the current step determines which bin (and thus which
    threshold) is used.

    Args:
        step_bins: list of ``(lo, hi)`` half-open intervals ``[lo, hi)``.
        quantile: quantile within each bin used to compute the threshold.
    """

    def __init__(
        self,
        step_bins: List[Tuple[int, int]] | None = None,
        quantile: float = 0.95,
    ):
        if step_bins is None:
            step_bins = [(0, 1), (1, 5), (5, 20), (20, 50), (50, int(1e9))]
        self.step_bins = [(int(lo), int(hi)) for lo, hi in step_bins]
        self.quantile = quantile
        self.bin_thresholds: List[Tuple[int, int, float]] = []

    def fit(self, scores, steps, trajectory_ids):
        scores = np.asarray(scores, dtype=float).ravel()
        s = np.asarray(steps, dtype=int).ravel()
        self.bin_thresholds = []
        for lo, hi in self.step_bins:
            mask = (s >= lo) & (s < hi)
            thr = float(np.quantile(scores[mask], self.quantile))
            self.bin_thresholds.append((lo, hi, thr))

    def _threshold_for_step(self, step: int) -> float:
        for lo, hi, thr in self.bin_thresholds:
            if lo <= step < hi:
                return thr
        return float("inf")

    def should_flag(self, score, step):
        thr = self._threshold_for_step(step)
        if np.isnan(thr):
            return False
        return score > thr

    def should_flag_batch(self, scores, steps):
        scores = np.asarray(scores, dtype=float).ravel()
        steps = np.asarray(steps, dtype=int).ravel()
        flagged = np.zeros(scores.shape[0], dtype=bool)
        for lo, hi, thr in self.bin_thresholds:
            if np.isnan(thr):
                continue
            bin_mask = (steps >= lo) & (steps < hi)
            flagged[bin_mask] = scores[bin_mask] > thr
        return flagged

    def state_dict(self):
        return {
            "step_bins": self.step_bins,
            "quantile": self.quantile,
            "bin_thresholds": self.bin_thresholds,
        }

    def load_state_dict(self, d):
        self.step_bins = d["step_bins"]
        self.quantile = d["quantile"]
        self.bin_thresholds = [tuple(t) for t in d["bin_thresholds"]]
