from __future__ import annotations

from typing import Callable, Dict

import torch
from torch.nn.functional import cosine_similarity
from torch_scatter import scatter

EPS = 1e-10
VALID_AGGREGATIONS = ("min", "mean", "median", "max", "std", "gini")
FORCE_BASE_FEATURES = (
    "force_error_norm",
    "force_abs_error",
    "force_squared_error",
    "force_mag_diff",
    "force_cosine_similarity",
)
SCALAR_FEATURES = (
    "energy_abs_diff",
    "energy_abs_diff_per_atom",
    "online_force_norm_mean",
    "relative_force_abs_error",
    "relative_force_squared_error",
    "relative_force_error_norm",
    "relative_force_mag_diff",
)


def _num_molecules(batch_indices: torch.Tensor) -> int:
    if batch_indices.numel() == 0:
        return 0
    return int(batch_indices.max().item()) + 1


def _gini(values: torch.Tensor) -> torch.Tensor:
    vals = values.abs()
    if vals.numel() == 0 or vals.sum() < EPS:
        return torch.tensor(0.0, dtype=values.dtype, device=values.device)
    vals = torch.sort(vals).values
    n = vals.numel()
    idx = torch.arange(1, n + 1, dtype=vals.dtype, device=vals.device)
    return (2.0 * (idx * vals).sum() / (n * vals.sum())) - (n + 1.0) / n


def _aggregate_per_molecule(
    per_atom_values: torch.Tensor,
    batch_indices: torch.Tensor,
    aggregation: str,
) -> torch.Tensor:
    if aggregation not in VALID_AGGREGATIONS:
        raise ValueError(
            f"Unknown aggregation '{aggregation}'. Valid: {', '.join(VALID_AGGREGATIONS)}"
        )

    n_mols = _num_molecules(batch_indices)
    if n_mols == 0:
        return torch.empty(
            0, dtype=per_atom_values.dtype, device=per_atom_values.device
        )

    if aggregation in ("min", "mean", "max"):
        return scatter(
            per_atom_values,
            batch_indices,
            dim=0,
            dim_size=n_mols,
            reduce=aggregation,
        )

    if aggregation == "std":
        mean = scatter(
            per_atom_values, batch_indices, dim=0, dim_size=n_mols, reduce="mean"
        )
        centered = per_atom_values - mean[batch_indices]
        var = scatter(
            centered * centered, batch_indices, dim=0, dim_size=n_mols, reduce="mean"
        )
        return torch.sqrt(var)

    out = torch.empty(
        n_mols, dtype=per_atom_values.dtype, device=per_atom_values.device
    )
    for i in range(n_mols):
        vals = per_atom_values[batch_indices == i]
        if vals.numel() == 0:
            out[i] = 0.0
        elif aggregation == "median":
            out[i] = torch.median(vals)
        else:
            out[i] = _gini(vals)
    return out


def compute_force_error_norm(
    neural_forces: torch.Tensor,
    online_forces: torch.Tensor,
    batch_indices: torch.Tensor,
    aggregation: str = "mean",
) -> torch.Tensor:
    per_atom = torch.norm(neural_forces - online_forces, dim=1)
    return _aggregate_per_molecule(per_atom, batch_indices, aggregation)


def compute_force_abs_error(
    neural_forces: torch.Tensor,
    online_forces: torch.Tensor,
    batch_indices: torch.Tensor,
    aggregation: str = "mean",
) -> torch.Tensor:
    per_atom = (neural_forces - online_forces).abs().mean(dim=1)
    return _aggregate_per_molecule(per_atom, batch_indices, aggregation)


def compute_force_squared_error(
    neural_forces: torch.Tensor,
    online_forces: torch.Tensor,
    batch_indices: torch.Tensor,
    aggregation: str = "mean",
) -> torch.Tensor:
    per_atom = ((neural_forces - online_forces) ** 2).mean(dim=1)
    return _aggregate_per_molecule(per_atom, batch_indices, aggregation)


def compute_force_mag_diff(
    neural_forces: torch.Tensor,
    online_forces: torch.Tensor,
    batch_indices: torch.Tensor,
    aggregation: str = "mean",
) -> torch.Tensor:
    per_atom = (
        torch.norm(neural_forces, dim=1) - torch.norm(online_forces, dim=1)
    ).abs()
    return _aggregate_per_molecule(per_atom, batch_indices, aggregation)


def compute_force_cosine_similarity(
    neural_forces: torch.Tensor,
    online_forces: torch.Tensor,
    batch_indices: torch.Tensor,
    aggregation: str = "mean",
) -> torch.Tensor:
    per_atom = cosine_similarity(neural_forces, online_forces, dim=1)
    return _aggregate_per_molecule(per_atom, batch_indices, aggregation)


def compute_energy_abs_diff(
    neural_energy: torch.Tensor,
    online_energy: torch.Tensor,
) -> torch.Tensor:
    return (neural_energy - online_energy).abs().view(-1)


def compute_energy_abs_diff_per_atom(
    neural_energy: torch.Tensor,
    online_energy: torch.Tensor,
    n_atoms: torch.Tensor,
) -> torch.Tensor:
    return compute_energy_abs_diff(neural_energy, online_energy) / n_atoms.to(
        dtype=online_energy.dtype
    )


def compute_online_force_norm_mean(
    online_forces: torch.Tensor,
    batch_indices: torch.Tensor,
) -> torch.Tensor:
    per_atom_norm = torch.norm(online_forces, dim=1)
    return _aggregate_per_molecule(per_atom_norm, batch_indices, "mean")


def resolve_uncertainty_feature_name(
    feature_name: str,
    aggregation: str | None = None,
) -> str:
    if feature_name in SCALAR_FEATURES:
        if aggregation is not None:
            raise ValueError(f"Feature '{feature_name}' does not take aggregation.")
        return feature_name

    if feature_name in FORCE_BASE_FEATURES:
        if aggregation is None:
            raise ValueError(
                f"Feature '{feature_name}' requires aggregation "
                f"({', '.join(VALID_AGGREGATIONS)})."
            )
        candidate = f"{feature_name}_{aggregation}"
        if candidate not in {
            f"{base}_{agg}"
            for base in FORCE_BASE_FEATURES
            for agg in VALID_AGGREGATIONS
        }:
            raise ValueError(f"Unsupported force feature '{candidate}'")
        return candidate

    if any(
        feature_name == f"{base}_{agg}"
        for base in FORCE_BASE_FEATURES
        for agg in VALID_AGGREGATIONS
    ):
        if aggregation is not None:
            raise ValueError(
                f"Feature '{feature_name}' is already aggregated; do not pass aggregation."
            )
        return feature_name

    raise ValueError(f"Unknown feature '{feature_name}'")


def compute_uncertainty_feature(
    feature_name: str,
    aggregation: str | None,
    neural_forces: torch.Tensor,
    online_forces: torch.Tensor,
    batch_indices: torch.Tensor,
    neural_energy: torch.Tensor | None = None,
    online_energy: torch.Tensor | None = None,
    n_atoms: torch.Tensor | None = None,
) -> torch.Tensor:
    resolved = resolve_uncertainty_feature_name(feature_name, aggregation)

    force_fns: Dict[str, Callable[..., torch.Tensor]] = {
        "force_error_norm": compute_force_error_norm,
        "force_abs_error": compute_force_abs_error,
        "force_squared_error": compute_force_squared_error,
        "force_mag_diff": compute_force_mag_diff,
        "force_cosine_similarity": compute_force_cosine_similarity,
    }

    for base_name, fn in force_fns.items():
        prefix = f"{base_name}_"
        if resolved.startswith(prefix):
            agg = resolved[len(prefix) :]
            return fn(neural_forces, online_forces, batch_indices, aggregation=agg)

    if resolved == "energy_abs_diff":
        if neural_energy is None or online_energy is None:
            raise ValueError("energy tensors are required for energy_abs_diff")
        return compute_energy_abs_diff(neural_energy, online_energy)

    if resolved == "energy_abs_diff_per_atom":
        if neural_energy is None or online_energy is None or n_atoms is None:
            raise ValueError(
                "energy tensors and n_atoms are required for energy_abs_diff_per_atom"
            )
        return compute_energy_abs_diff_per_atom(neural_energy, online_energy, n_atoms)

    if resolved == "online_force_norm_mean":
        return compute_online_force_norm_mean(online_forces, batch_indices)

    if resolved == "relative_force_abs_error":
        num = compute_force_abs_error(
            neural_forces, online_forces, batch_indices, aggregation="mean"
        )
        den = compute_online_force_norm_mean(online_forces, batch_indices).clamp_min(
            EPS
        )
        return num / den

    if resolved == "relative_force_squared_error":
        num = compute_force_squared_error(
            neural_forces, online_forces, batch_indices, aggregation="mean"
        )
        den = compute_online_force_norm_mean(online_forces, batch_indices).clamp_min(
            EPS
        )
        return num / den

    if resolved == "relative_force_error_norm":
        num = compute_force_error_norm(
            neural_forces, online_forces, batch_indices, aggregation="mean"
        )
        den = compute_online_force_norm_mean(online_forces, batch_indices).clamp_min(
            EPS
        )
        return num / den

    if resolved == "relative_force_mag_diff":
        num = compute_force_mag_diff(
            neural_forces, online_forces, batch_indices, aggregation="mean"
        )
        den = compute_online_force_norm_mean(online_forces, batch_indices).clamp_min(
            EPS
        )
        return num / den

    raise ValueError(f"Unsupported uncertainty feature '{resolved}'")
