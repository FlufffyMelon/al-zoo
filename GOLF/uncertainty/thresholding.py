from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ThresholdStrategy(ABC):
    """Base class for uncertainty threshold strategies."""

    @abstractmethod
    def should_flag(self, score: float, step: int) -> bool:
        """Return ``True`` if a single state should be flagged."""

    @abstractmethod
    def should_flag_batch(self, scores: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """Vectorised version.  Returns boolean mask ``(N,)``."""


class FixedThreshold(ThresholdStrategy):
    """Preset scalar threshold: flags states whose score exceeds *threshold*."""

    def __init__(self, threshold: float = 0.0):
        self.threshold = threshold

    def should_flag(self, score, step):
        return score > self.threshold

    def should_flag_batch(self, scores, steps):
        return np.asarray(scores) > self.threshold
