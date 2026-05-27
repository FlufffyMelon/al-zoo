"""Calculation methods for neural oracle criteria.

This module provides reusable functions for computing various uncertainty criteria
used by NeuralOracle to decide when to trigger DFT calculations.
"""

import torch
from torch.nn.functional import cosine_similarity
from torch_scatter import scatter


def compute_mean_force_mse(neural_forces, online_forces, batch_indices):
    """Compute mean force MSE per molecule.

    Args:
        neural_forces: Tensor of shape [n_atoms, 3] with neural network forces
        online_forces: Tensor of shape [n_atoms, 3] with online/oracle forces
        batch_indices: Tensor of shape [n_atoms] mapping atoms to molecules

    Returns:
        Tensor of shape [n_molecules] with mean MSE per molecule
    """
    per_atom_mse = ((neural_forces - online_forces) ** 2).mean(dim=1)
    mean_mse = scatter(
        per_atom_mse,
        batch_indices,
        dim=0,
        dim_size=batch_indices.max() + 1,
        reduce="mean",
    )
    return mean_mse


def compute_mean_force_cosine_similarity(neural_forces, online_forces, batch_indices):
    """Compute mean cosine similarity between neural and online forces per molecule.

    Args:
        neural_forces: Tensor of shape [n_atoms, 3] with neural network forces
        online_forces: Tensor of shape [n_atoms, 3] with online/oracle forces
        batch_indices: Tensor of shape [n_atoms] mapping atoms to molecules

    Returns:
        Tensor of shape [n_molecules] with mean cosine similarity per molecule
    """
    per_atom_cos = cosine_similarity(neural_forces, online_forces, dim=1)
    mean_cos = scatter(
        per_atom_cos,
        batch_indices,
        dim=0,
        dim_size=batch_indices.max() + 1,
        reduce="mean",
    )
    return mean_cos


def compute_max_force_error_norm(neural_forces, online_forces, batch_indices):
    """Compute max force error norm per molecule.

    Computes max(||F_neural - F_online||) for each molecule.

    Args:
        neural_forces: Tensor of shape [n_atoms, 3] with neural network forces
        online_forces: Tensor of shape [n_atoms, 3] with online/oracle forces
        batch_indices: Tensor of shape [n_atoms] mapping atoms to molecules

    Returns:
        Tensor of shape [n_molecules] with max force error norm per molecule
    """
    per_atom_force_error_norm = torch.norm(
        neural_forces - online_forces, dim=1
    )
    max_force_error_norm = scatter(
        per_atom_force_error_norm,
        batch_indices,
        dim=0,
        dim_size=batch_indices.max() + 1,
        reduce="max",
    )
    return max_force_error_norm


def compute_mean_force_mag_diff(neural_forces, online_forces, batch_indices):
    """Compute mean force magnitude difference per molecule.

    Computes mean(abs(||F_neural|| - ||F_online||)) for each molecule.

    Args:
        neural_forces: Tensor of shape [n_atoms, 3] with neural network forces
        online_forces: Tensor of shape [n_atoms, 3] with online/oracle forces
        batch_indices: Tensor of shape [n_atoms] mapping atoms to molecules

    Returns:
        Tensor of shape [n_molecules] with mean force magnitude difference per molecule
    """
    per_atom_force_mag_diff = (
        torch.norm(neural_forces, dim=1) - torch.norm(online_forces, dim=1)
    ).abs()
    mean_force_mag_diff = scatter(
        per_atom_force_mag_diff,
        batch_indices,
        dim=0,
        dim_size=batch_indices.max() + 1,
        reduce="mean",
    )
    return mean_force_mag_diff


def compute_mean_force_mse_max(neural_forces, online_forces, batch_indices):
    """Compute max of mean force MSE per molecule (for calibration).

    This is used in calibration to track the maximum MSE value across a trajectory.
    It computes per-atom MSE, then takes max per molecule across atoms and dimensions.

    Args:
        neural_forces: Tensor of shape [n_atoms, 3] with neural network forces
        online_forces: Tensor of shape [n_atoms, 3] with online/oracle forces
        batch_indices: Tensor of shape [n_atoms] mapping atoms to molecules

    Returns:
        Tensor of shape [n_molecules] with max MSE per molecule (max across atoms and dimensions)
    """
    per_atom_mse = (neural_forces - online_forces) ** 2  # [n_atoms, 3]
    # Scatter with max reduction gives [n_molecules, 3]
    mean_mse = scatter(
        per_atom_mse,
        batch_indices,
        dim=0,
        dim_size=batch_indices.max() + 1,
        reduce="max",
    )
    # Take max across the 3 dimensions to get [n_molecules]
    return mean_mse.max(dim=1)[0]
