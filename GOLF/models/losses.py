import logging
from typing import Literal, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.functional import l1_loss, mse_loss
from torch_geometric.utils import scatter


class BaseLoss(nn.Module):
    """
    Base class for loss functions.

    By design, these subclasses do NOT perform the final reduction
    because we use DDPLoss for the final cross-rank aggregation.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        raise NotImplementedError("BaseLoss is an abstract class.")


class MSELoss(BaseLoss):
    """
    Computes the mean squared error between pred and target.
    No final reduction is performed here.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return mse_loss(pred, target, reduction="none")


class L1AtomwiseLoss(BaseLoss):
    """
    Computes the atomwise L1 distance (absolute difference) between pred and target.
    No final reduction is performed here.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return l1_loss(pred, target, reduction="none").mean(dim=-1)


class L2AtomwiseLoss(BaseLoss):
    """
    Computes the atomwise MSE loss between pred and target.
    No final reduction is performed here.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return mse_loss(pred, target, reduction="none").mean(dim=-1)


class L2NormAtomwiseLoss(BaseLoss):
    """
    Computes the atomwise L2 distance (Euclidean norm) between pred and target.
    No final reduction is performed here.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # L2 distance over the last dimension
        return torch.linalg.vector_norm(pred - target, ord=2, dim=-1)


class L2MoleculewiseLoss(BaseLoss):
    """
    Computes the MSE per atom, then groups atoms by molecule via scatter,
    returning one loss value per molecule. Return mean loss per molecule.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # Compute the number of molecules in batch:
        num_molecules = batch.max().item() + 1

        # per-atom MSE loss: shape [N_atoms]
        atom_losses = mse_loss(pred, target, reduction="none").mean(dim=-1)

        # gather atoms to their respective molecules and compute mean per molecule
        mol_losses = scatter(
            atom_losses,
            batch,
            dim=0,
            dim_size=num_molecules,  # last element of batch is the number of molecules
            reduce="mean",
        )

        return mol_losses


class L1MoleculewiseLoss(BaseLoss):
    """
    Computes the L1 loss per atom, then groups atoms by molecule via scatter,
    returning one loss value per molecule. No final reduction is performed.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # per-atom L1 loss: shape [N_atoms]
        atom_losses = l1_loss(pred, target, reduction="none").mean(dim=-1)

        # gather atoms to their respective molecules and compute mean per molecule
        mol_losses = scatter(
            atom_losses,
            batch,
            dim=0,
            dim_size=batch[-1],  # last element of batch is the number of molecules
            reduce="mean",
        )

        return mol_losses


class L1PerAtomLoss(BaseLoss):
    """Absolute error divided by each system's atom count -- upstream's `per_atom_mae`.

    For a system-level extensive quantity, chiefly the energy. An unnormalised
    loss grades a 100-atom cell on a scale ~100x a 4-atom one, so with MPTrj
    cell sizes spanning that range most of the gradient comes from the largest
    cells in the batch. Dividing by the atom count weights every system equally
    and puts the term in eV/atom, which is also the unit the error is quoted in.

    `batch` is the atom -> system index; without it there is no atom count and
    the loss degrades to a plain L1 rather than silently normalising by the
    wrong thing.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # Energy arrives as [B] from some heads and [B, 1] from others; left as
        # is, an [B, 1] against a [B] broadcasts to [B, B] and quietly trains on
        # every cross pair.
        pred = pred.reshape(-1)
        target = target.reshape(-1)
        diff = (pred - target).abs()
        if batch is None:
            return diff
        natoms = torch.bincount(batch, minlength=diff.shape[0]).to(diff.dtype)
        return diff / natoms.clamp(min=1)


class NLLLossMVE(BaseLoss):
    """
    Computes the negative log likelihood loss per atom, then groups atoms by molecule via scatter,
    returning one loss value per molecule. Return mean loss per molecule.

    This implementation assumes a single scalar variance per atom that represents
    the uncertainty in the energy or force magnitude.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        assert ("forces_variance" or "energy_variance") in kwargs, (
            "forces_variance is required for NLLLossMVE"
        )

        # Get scalar variance for each atom
        if "forces_variance" in kwargs:
            clamped_variance = torch.clamp(
                kwargs["forces_variance"], min=1e-8
            )  # Shape [num_atoms]
        elif "energy_variance" in kwargs:
            clamped_variance = torch.clamp(
                kwargs["energy_variance"], min=1e-8
            )  # Shape [num_atoms]
        else:
            raise ValueError(
                "Either forces_variance or energy_variance must be provided"
            )

        # TODO: Fix torch.linalg.vector_norm -> MSE
        # Compute NLL per atom
        atom_losses = 0.5 * torch.log(
            2 * torch.pi * clamped_variance
        ) + torch.linalg.vector_norm(target - pred, dim=1) ** 2 / (2 * clamped_variance)

        # Get number of unique molecules in the batch

        # Gather atoms to their respective molecules and compute mean per molecule
        mol_losses = scatter(
            atom_losses,
            batch,
            dim=0,
            dim_size=batch.max().item() + 1,
            reduce="mean",
        )

        return mol_losses


class NLLLossDeepEvidential(BaseLoss):
    """
    Computes the negative log likelihood loss for Deep Evidential Regression.

    The loss is computed per atom, then grouped by molecule via scatter,
    returning one loss value per molecule.

    Loss formula (per atom):
    NLL = 1/2 * log(π/ν) - α * log(2*β*(1+ν))
          + (α + 1/2) * log((F - γ_F)² * ν + 2*β*(1+ν))
          + log(Γ(α) / Γ(α + 1/2))
          + λ * |F - γ_F| * (2*ν + α)

    Args:
        lambda_reg: Regularization coefficient (default: 0.2)
    """

    def __init__(self, lambda_reg: float = 0.2):
        super().__init__()
        self.lambda_reg = lambda_reg

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # Validate required parameters
        assert "nu" in kwargs, "nu is required for NLLLossDeepEvidential"
        assert "alpha" in kwargs, "alpha is required for NLLLossDeepEvidential"
        assert "beta" in kwargs, "beta is required for NLLLossDeepEvidential"

        nu = kwargs["nu"]  # Shape [num_atoms]
        alpha = kwargs["alpha"]  # Shape [num_atoms]
        beta = kwargs["beta"]  # Shape [num_atoms]

        # Clamp parameters for numerical stability
        nu = torch.clamp(nu, min=1e-9)
        alpha = torch.clamp(alpha, min=1.0 + 1e-9)  # α must be > 1
        beta = torch.clamp(beta, min=1e-9)

        # Compute squared error per atom: (F - γ_F)² summed over 3D
        # pred and target have shape [num_atoms, 3]
        squared_error = torch.sum((target - pred) ** 2, dim=-1)  # Shape [num_atoms]

        # Compute L1 error magnitude per atom
        l1_error = torch.sqrt(squared_error + 1e-9)  # Shape [num_atoms]

        # Compute the NLL terms
        # Term 1: 1/2 * log(π/ν)
        term1 = 0.5 * torch.log(torch.pi / nu)

        # Term 2: -α * log(2*β*(1+ν))
        term2 = -alpha * torch.log(2 * beta * (1 + nu))

        # Term 3: (α + 1/2) * log((F - γ_F)² * ν + 2*β*(1+ν))
        inner = squared_error * nu + 2 * beta * (1 + nu)
        term3 = (alpha + 0.5) * torch.log(inner)

        # Term 4: log(Γ(α) / Γ(α + 1/2)) = log(Γ(α)) - log(Γ(α + 1/2))
        term4 = torch.lgamma(alpha) - torch.lgamma(alpha + 0.5)

        # Term 5 (regularization): λ * |F - γ_F| * (2*ν + α)
        term5 = self.lambda_reg * l1_error * (2 * nu + alpha)

        # Total NLL per atom
        atom_losses = term1 + term2 + term3 + term4 + term5

        # Gather atoms to their respective molecules and compute mean per molecule
        num_molecules = batch.max().item() + 1
        mol_losses = scatter(
            atom_losses,
            batch,
            dim=0,
            dim_size=num_molecules,
            reduce="mean",
        )

        return mol_losses


# Map string identifiers to corresponding loss classes
loss_mapping = {
    "L2_moleculewise": L2MoleculewiseLoss,
    "L1_moleculewise": L1MoleculewiseLoss,
    "L2_norm_atomwise": L2NormAtomwiseLoss,
    "L1_atomwise": L1AtomwiseLoss,
    "L2_atomwise": L2AtomwiseLoss,
    "NLL_MVE": NLLLossMVE,
    "NLL_DeepEvidential": NLLLossDeepEvidential,
}


class DDPLoss(nn.Module):
    """
    A wrapper around a loss function that handles NaN values and ensures correct
    reduction for DDP (Distributed Data Parallel) training.

    The main challenge is that DDP averages gradients over replicas, which only works
    if the dimension being averaged is consistent across replicas. In our case, the
    number of atoms per batch can vary between replicas, especially when the dataset
    size is not divisible by the batch size.

    The class supports two reduction modes:
    - "mean": Computes the mean loss across all samples, properly handling DDP
    - "sum": Simply sums the loss values
    """

    def __init__(
        self,
        loss: nn.Module,
        reduction: Literal["mean", "sum"] = "mean",
    ) -> None:
        """
        Args:
            loss (nn.Module): Loss function to use
            reduction (str): Reduction method, either "mean" or "sum"
        """
        self.reduction_map = {
            "mean": self.mean,
            "sum": self.sum,
        }
        super().__init__()
        assert reduction in self.reduction_map, (
            "Reduction must be one of: 'mean', 'sum'"
        )
        self.loss = loss
        self.reduction_fn = self.reduction_map[reduction]

    def sum(
        self,
        loss: torch.Tensor,
    ) -> torch.Tensor:
        """Reduces the loss to a single scalar via summation."""
        return torch.sum(loss)

    def _ddp_mean(
        self,
        num_samples: torch.Tensor,
        loss: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the corrected mean in case of per-atom loss function."""
        global_samples = torch.tensor(num_samples, device=loss.device)
        dist.all_reduce(global_samples, op=dist.ReduceOp.SUM)
        # Multiply by world size since gradients are averaged across DDP replicas
        return loss * dist.get_world_size() / global_samples

    def mean(
        self,
        loss: torch.Tensor,
    ) -> torch.Tensor:
        """Computes mean loss across all samples."""
        num_samples = loss.numel()
        loss = torch.sum(loss)
        return self._ddp_mean(num_samples, loss)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            pred (torch.Tensor): Prediction tensor
            target (torch.Tensor): Target tensor of the same shape
            natoms (torch.Tensor): Number of atoms per molecule
            **kwargs: Additional arguments to pass to the underlying loss function

        Returns:
            torch.Tensor: The reduced loss value
        """
        assert pred.shape == target.shape, (
            f"Mismatched shapes: {pred.shape} and {target.shape}"
        )

        # zero out nans, if any
        found_nans_or_infs = not torch.all(pred.isfinite())
        if found_nans_or_infs is True:
            logging.warning("Found nans while computing loss")
            pred = torch.nan_to_num(pred, nan=0.0)

        loss = self.loss(pred, target, batch, **kwargs)
        return self.reduction_fn(loss)
