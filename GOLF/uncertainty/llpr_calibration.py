# Ported / adapted from the metatrain repository:
# https://github.com/metatensor/metatrain
# Original: src/metatrain/uncertainty/llpr/calibration.py
# License: BSD 3-Clause (metatrain)
#
# Only RatioCalibrator (squared_residuals + absolute_residuals) is ported.
# GaussianCRPSCalibrator is intentionally omitted.

import math
from typing import Dict, Literal

import torch


class RatioCalibrator:
    """Accumulate per-batch statistics and compute the LLPR calibration
    multiplier *alpha* as a ratio of mean (squared or absolute) residuals to
    mean (squared or absolute) raw uncertainties.

    Parameters
    ----------
    method:
        * ``"squared_residuals"`` — minimises the Gaussian NLL; equivalent to
          RMSE-style scaling (alpha = sqrt(mean(r²) / mean(σ²))).
        * ``"absolute_residuals"`` — MAE-style scaling with Gaussian
          correction factor sqrt(π/2) so that alpha estimates the Gaussian σ.

    Usage::

        cal = RatioCalibrator(method="squared_residuals")
        for batch in loader:
            residuals = pred - target          # (N,) or (N, M)
            uncertainties = model.sigma(batch)  # same shape
            cal.update("energy_uncertainty", residuals, uncertainties)
        multipliers = cal.finalize()           # {"energy_uncertainty": Tensor scalar}
    """

    def __init__(
        self,
        method: Literal["squared_residuals", "absolute_residuals"] = "squared_residuals",
    ) -> None:
        if method not in ("squared_residuals", "absolute_residuals"):
            raise ValueError(
                f"Unknown calibration method '{method}'. "
                "Choose 'squared_residuals' or 'absolute_residuals'."
            )
        self.method = method
        self.sums: Dict[str, torch.Tensor] = {}
        self.counts: Dict[str, torch.Tensor] = {}

    def update(
        self,
        *,
        uncertainty_name: str,
        residuals: torch.Tensor,
        uncertainties: torch.Tensor,
    ) -> None:
        """Accumulate statistics for one mini-batch.

        Parameters
        ----------
        uncertainty_name:
            Key used to group statistics (e.g. ``"energy_uncertainty"``).
        residuals:
            Predicted minus true values; shape ``(N,)`` or ``(N, M)``.
        uncertainties:
            Raw (un-calibrated) per-sample uncertainties; same shape as
            *residuals*. Must be positive.
        """
        r = residuals.detach().to(torch.float64)
        u = uncertainties.detach().to(torch.float64)

        if self.method == "absolute_residuals":
            ratios = r.abs() / u
        else:
            ratios = r ** 2 / u ** 2

        ratios_sum = ratios.sum(dim=0)
        count = torch.tensor(
            ratios.shape[0], dtype=torch.long, device=ratios.device
        )

        if uncertainty_name not in self.sums:
            self.sums[uncertainty_name] = ratios_sum
            self.counts[uncertainty_name] = count
        else:
            self.sums[uncertainty_name] = self.sums[uncertainty_name] + ratios_sum
            self.counts[uncertainty_name] = self.counts[uncertainty_name] + count

    def finalize(self, distributed: bool = True) -> Dict[str, torch.Tensor]:
        """Compute and return the calibration multiplier per uncertainty head.

        Parameters
        ----------
        distributed:
            All-reduce the accumulated statistics before computing alpha. Set
            this when each rank accumulated a *different* shard. Pass ``False``
            when every rank already accumulated identical statistics, otherwise
            the reduction is pure overhead (the ratio is unchanged, since sums
            and counts scale together).

        Returns
        -------
        Dict[str, torch.Tensor]
            Mapping from ``uncertainty_name`` to a scalar ``alpha`` tensor
            (dtype float64).
        """
        if (
            distributed
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            # NCCL cannot reduce CPU tensors, and callers naturally accumulate
            # residuals on the CPU — stage the collective on the backend device.
            if torch.distributed.get_backend() == "nccl":
                comm_device = torch.device("cuda", torch.cuda.current_device())
            else:
                comm_device = torch.device("cpu")
            for k in self.sums:
                for store in (self.sums, self.counts):
                    src = store[k]
                    buf = src.to(comm_device)
                    torch.distributed.all_reduce(
                        buf, op=torch.distributed.ReduceOp.SUM
                    )
                    store[k] = buf.to(src.device)

        multipliers: Dict[str, torch.Tensor] = {}
        for k in self.sums:
            denom = self.counts[k].to(torch.float64)
            if self.method == "absolute_residuals":
                alpha = (self.sums[k] / denom) * math.sqrt(math.pi / 2.0)
            else:
                alpha = torch.sqrt(self.sums[k] / denom)
            multipliers[k] = alpha

        return multipliers
