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


class NLLLossMVE(BaseLoss):
    """
    Gaussian negative log likelihood against an MVE variance head. Returns one
    loss value per molecule; no final reduction is performed.

    ``target="forces"`` matches a per-atom isotropic variance against the 3D
    force residual, then averages over the atoms of each molecule.

    ``target="energy"`` matches the per-molecule energy residual against the
    SUM of the per-atom energy variances. The sum is the right reduction
    because the predicted energy is itself a sum of per-atom contributions, so
    treating those contributions as independent makes the molecular variance
    additive. This mirrors ``energy_variance_sum`` in
    scripts/utils/compute_uncertainty.py.

    ``beta_nll`` enables the beta-NLL weighting of Seitzer et al. (ICLR 2022):
    each sample's NLL is scaled by a detached ``variance ** beta_nll``. The
    gradient of the raw NLL w.r.t. the mean carries a 1/variance factor, so as
    the variance head shrinks, the branch's effective weight grows without
    bound and starves whatever else shares the objective. beta_nll=1 cancels
    that factor exactly (mean trains as if under MSE, variance still fits the
    residual); 0 is the raw NLL. Default 0.0 keeps existing configs unchanged.
    """

    def __init__(
        self,
        target: Literal["forces", "energy"] = "forces",
        beta_nll: float = 0.0,
    ):
        super().__init__()
        assert target in ("forces", "energy"), (
            f"target must be 'forces' or 'energy', got {target!r}"
        )
        assert 0.0 <= beta_nll <= 1.0, f"beta_nll must be in [0, 1], got {beta_nll}"
        self.target = target
        self.beta_nll = beta_nll

    def _apply_beta_nll(
        self, losses: torch.Tensor, variance: torch.Tensor
    ) -> torch.Tensor:
        if self.beta_nll == 0.0:
            return losses
        return losses * variance.detach() ** self.beta_nll

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        num_molecules = batch.max().item() + 1

        if self.target == "energy":
            assert "energy_variance" in kwargs, (
                "energy_variance is required for NLLLossMVE(target='energy'); "
                "set return_energy_variance=True on the model"
            )
            mol_variance = torch.clamp(
                scatter(
                    kwargs["energy_variance"],
                    batch,
                    dim=0,
                    dim_size=num_molecules,
                    reduce="sum",
                ),
                min=1e-8,
            )  # Shape [num_molecules]
            mol_losses = 0.5 * torch.log(2 * torch.pi * mol_variance) + (
                target - pred
            ) ** 2 / (2 * mol_variance)
            return self._apply_beta_nll(mol_losses, mol_variance)

        assert "forces_variance" in kwargs, (
            "forces_variance is required for NLLLossMVE(target='forces'); "
            "set return_force_variance=True on the model"
        )
        clamped_variance = torch.clamp(
            kwargs["forces_variance"], min=1e-8
        )  # Shape [num_atoms]

        # TODO: Fix torch.linalg.vector_norm -> MSE
        # Compute NLL per atom
        atom_losses = 0.5 * torch.log(
            2 * torch.pi * clamped_variance
        ) + torch.linalg.vector_norm(target - pred, dim=1) ** 2 / (2 * clamped_variance)
        atom_losses = self._apply_beta_nll(atom_losses, clamped_variance)

        # Gather atoms to their respective molecules and compute mean per molecule
        mol_losses = scatter(
            atom_losses,
            batch,
            dim=0,
            dim_size=num_molecules,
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

    ``target="energy"`` applies the identical NIG likelihood to the scalar
    energy residual instead, consuming the per-MOLECULE nu/alpha/beta emitted
    by DimeNetPlusPlusDeepEvidential(evidential_target="energy"). Nothing is
    scattered in that branch because the loss is already per-molecule.

    Args:
        lambda_reg: Regularization coefficient (default: 0.2)
        target: which residual the evidential parameters describe
        beta_nll: beta-NLL exponent, as in NLLLossMVE. The NIG likelihood has
            the same 1/variance gradient scaling on the mean, so the loss is
            scaled by a detached ``(beta / (alpha - 1)) ** beta_nll`` — that
            ratio is the NIG aleatoric variance, the analogue of MVE's sigma².
            Default 0.0 leaves the raw NIG likelihood untouched.
    """

    def __init__(
        self,
        lambda_reg: float = 0.2,
        target: Literal["forces", "energy"] = "forces",
        beta_nll: float = 0.0,
    ):
        super().__init__()
        assert target in ("forces", "energy"), (
            f"target must be 'forces' or 'energy', got {target!r}"
        )
        assert 0.0 <= beta_nll <= 1.0, f"beta_nll must be in [0, 1], got {beta_nll}"
        self.lambda_reg = lambda_reg
        self.target = target
        self.beta_nll = beta_nll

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

        # Shape [num_atoms] when target="forces", [num_molecules] when "energy"
        nu = kwargs["nu"]
        alpha = kwargs["alpha"]
        beta = kwargs["beta"]

        # Clamp parameters for numerical stability
        nu = torch.clamp(nu, min=1e-9)
        alpha = torch.clamp(alpha, min=1.0 + 1e-9)  # α must be > 1
        beta = torch.clamp(beta, min=1e-9)

        if self.target == "energy":
            # pred and target have shape [num_molecules]
            squared_error = (target - pred) ** 2
        else:
            # Compute squared error per atom: (F - γ_F)² summed over 3D
            # pred and target have shape [num_atoms, 3]
            squared_error = torch.sum((target - pred) ** 2, dim=-1)  # Shape [num_atoms]

        # Compute L1 error magnitude
        l1_error = torch.sqrt(squared_error + 1e-9)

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

        losses = term1 + term2 + term3 + term4 + term5

        if self.beta_nll > 0.0:
            aleatoric_variance = beta / (alpha - 1.0)
            losses = losses * aleatoric_variance.detach() ** self.beta_nll

        if self.target == "energy":
            return losses

        # Gather atoms to their respective molecules and compute mean per molecule
        num_molecules = batch.max().item() + 1
        mol_losses = scatter(
            losses,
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
