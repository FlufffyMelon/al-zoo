from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Batch, Data

EPS = 1e-10

BASE_METRICS = [
    "force_error_norm",
    "force_abs_error",
    "force_squared_error",
    "force_mag_diff",
    "force_cosine_similarity",
]
AGGREGATIONS = ["min", "mean", "median", "max", "std", "gini"]

FEATURE_NAMES: List[str] = []
for _m in BASE_METRICS:
    for _a in AGGREGATIONS:
        FEATURE_NAMES.append(f"{_m}_{_a}")
FEATURE_NAMES += [
    "energy_abs_diff",
    "energy_abs_diff_per_atom",
    "online_force_norm_mean",
    "relative_force_abs_error",
    "relative_force_squared_error",
    "relative_force_error_norm",
    "relative_force_mag_diff",
]
NUM_FEATURES = len(FEATURE_NAMES)


def _gini_np(values: np.ndarray) -> float:
    v = np.sort(np.abs(values))
    n = len(v)
    if n == 0 or v.sum() < EPS:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * (idx * v).sum() / (n * v.sum())) - (n + 1.0) / n)


def _per_atom_metrics_np(
    f_online: np.ndarray, f_oracle: np.ndarray
) -> Dict[str, np.ndarray]:
    diff = f_oracle - f_online
    error_norm = np.linalg.norm(diff, axis=1)
    norm_online = np.linalg.norm(f_online, axis=1)
    norm_oracle = np.linalg.norm(f_oracle, axis=1)
    mag_diff = np.abs(norm_oracle - norm_online)
    cos_sim = (f_online * f_oracle).sum(axis=1) / (norm_online * norm_oracle + EPS)
    return {
        "force_error_norm": error_norm,
        "force_abs_error": np.abs(diff).mean(axis=1),
        "force_squared_error": (diff**2).mean(axis=1),
        "force_mag_diff": mag_diff,
        "force_cosine_similarity": cos_sim,
    }


def _aggregate_np(values: np.ndarray) -> Dict[str, float]:
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
        "std": float(np.std(values)),
        "gini": _gini_np(values),
    }


def _features_for_single_mol(
    f_online: np.ndarray,
    f_oracle: np.ndarray,
    e_online: float,
    e_oracle: float,
    n_atoms: int,
) -> np.ndarray:
    """Compute the feature vector for a single molecule. Returns (NUM_FEATURES,)."""
    atom_metrics = _per_atom_metrics_np(f_online, f_oracle)
    row = []
    for metric_name in BASE_METRICS:
        per_atom_vals = atom_metrics[metric_name]
        aggs = _aggregate_np(per_atom_vals)
        for agg_name in AGGREGATIONS:
            row.append(aggs[agg_name])

    row.append(abs(e_oracle - e_online))
    row.append(abs(e_oracle - e_online) / n_atoms)
    online_norms = np.linalg.norm(f_online, axis=1)
    mean_online_norm = float(online_norms.mean()) + EPS
    row.append(float(online_norms.mean()))

    row.append(float(atom_metrics["force_abs_error"].mean()) / mean_online_norm)
    row.append(float(atom_metrics["force_squared_error"].mean()) / mean_online_norm)
    row.append(float(atom_metrics["force_error_norm"].mean()) / mean_online_norm)
    row.append(float(atom_metrics["force_mag_diff"].mean()) / mean_online_norm)
    return np.array(row, dtype=np.float64)


def compute_disagreement_features(
    online_forces: Tensor,
    oracle_forces: Tensor,
    batch_indices: Tensor,
    online_energy: Tensor,
    oracle_energy: Tensor,
    n_atoms: Tensor,
) -> np.ndarray:
    """Compute disagreement features between online NNP and oracle for a batch.

    All inputs refer to the **same** set of conformations.

    Args:
        online_forces: (total_atoms, 3) from online NNP.
        oracle_forces: (total_atoms, 3) from neural oracle.
        batch_indices: (total_atoms,) molecule assignment per atom.
        online_energy: (n_molecules,) from online NNP.
        oracle_energy: (n_molecules,) from neural oracle.
        n_atoms: (n_molecules,) number of atoms per molecule.

    Returns:
        numpy array of shape (n_molecules, NUM_FEATURES).
    """
    f_on = online_forces.detach().cpu().numpy()
    f_or = oracle_forces.detach().cpu().numpy()
    e_on = online_energy.detach().cpu().numpy().ravel()
    e_or = oracle_energy.detach().cpu().numpy().ravel()
    n_atoms_np = n_atoms.detach().cpu().numpy()
    n_mols = int(n_atoms_np.shape[0])

    splits = np.cumsum(n_atoms_np)[:-1]
    f_on_split = np.split(f_on, splits)
    f_or_split = np.split(f_or, splits)

    result = np.empty((n_mols, NUM_FEATURES), dtype=np.float64)
    for i in range(n_mols):
        result[i] = _features_for_single_mol(
            f_on_split[i], f_or_split[i], e_on[i], e_or[i], int(n_atoms_np[i])
        )
    return result


def compute_training_data(
    data_list: List[Data],
    online_model: torch.nn.Module,
    oracle_model: torch.nn.Module,
    device: str = "cuda:0",
    batch_size: int = 64,
    collect_embeddings: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run both models on *data_list* and compute features + GT force MAE.

    Each element of *data_list* must have ``pos``, ``z``, ``forces`` (GT),
    and ``energy`` (GT, scalar or 1-element tensor).

    When ``collect_embeddings`` is True, also returns per-molecule latent
    embeddings from the *online* model obtained by mean-pooling
    ``online_model.atom_embeddings`` (or ``online_model.nnp.atom_embeddings``
    when present) after each forward pass.

    Returns:
        (features, gt_force_mae, embeddings) where shapes are
        (N, NUM_FEATURES), (N,), and (N, emb_dim) or ``None``.
    """
    online_model.eval()
    oracle_model.eval()

    all_features: List[np.ndarray] = []
    all_gt_mae: List[float] = []
    all_embeddings: List[np.ndarray] = []

    for start in range(0, len(data_list), batch_size):
        chunk = data_list[start : start + batch_size]
        batch = Batch.from_data_list(chunk).to(device)
        n_atoms_list = (batch.ptr[1:] - batch.ptr[:-1]).cpu()

        out = online_model(batch)
        on_energy = out["energy"].detach().cpu()
        on_forces = out["forces"].detach().cpu()

        if collect_embeddings:
            # Support both wrapped and bare models: prefer .nnp.atom_embeddings
            nnp = getattr(online_model, "nnp", online_model)
            atom_emb = getattr(nnp, "atom_embeddings", None)
            if atom_emb is None:
                raise AttributeError(
                    "collect_embeddings=True but online_model (or its .nnp) "
                    "does not expose .atom_embeddings"
                )
            atom_emb = atom_emb.detach().float().cpu()  # (total_atoms, emb_dim)
            batch_idx = batch.batch.cpu()
            n_mols = int(batch_idx.max().item()) + 1
            emb_dim = atom_emb.shape[1]

            mol_emb = torch.zeros(n_mols, emb_dim, dtype=torch.float32)
            counts = torch.zeros(n_mols, dtype=torch.float32)
            mol_emb.scatter_add_(
                0,
                batch_idx.unsqueeze(1).expand(-1, emb_dim),
                atom_emb,
            )
            counts.scatter_add_(
                0,
                batch_idx,
                torch.ones(batch_idx.shape[0], dtype=torch.float32),
            )
            mol_emb /= counts.unsqueeze(1).clamp(min=1.0)
            all_embeddings.append(mol_emb.numpy())

        out = oracle_model(batch)
        or_energy = out["energy"].detach().cpu()
        or_forces = out["forces"].detach().cpu()

        feats = compute_disagreement_features(
            on_forces,
            or_forces,
            batch.batch.cpu(),
            on_energy,
            or_energy,
            n_atoms_list,
        )
        all_features.append(feats)

        on_forces_np = on_forces.numpy()
        gt_forces_list = []
        for d in chunk:
            f = d.forces
            if isinstance(f, Tensor):
                gt_forces_list.append(f.numpy())
            else:
                gt_forces_list.append(np.asarray(f))

        splits = np.cumsum(n_atoms_list.numpy())[:-1]
        on_f_split = np.split(on_forces_np, splits)
        for on_f, gt_f in zip(on_f_split, gt_forces_list):
            all_gt_mae.append(float(np.abs(on_f - gt_f).mean()))

    features = np.concatenate(all_features, axis=0)
    gt_force_mae = np.array(all_gt_mae, dtype=np.float64)
    embeddings = np.concatenate(all_embeddings, axis=0) if collect_embeddings else None
    return features, gt_force_mae, embeddings


def load_data_from_trajectory_db(
    trajectories_db_path: str,
    max_samples: int | None = None,
) -> List[Data]:
    """Load states from an ASE trajectory DB as PyG Data objects.

    Args:
        trajectories_db_path: Path to the ASE database.
        max_samples: If set, return at most this many entries
            (randomly sampled when the DB is larger).

    Each returned ``Data`` has ``pos``, ``z``, ``forces``, ``energy``.
    """
    import random
    from ase.db import connect

    data_list: List[Data] = []
    with connect(trajectories_db_path) as db:
        for row in db.select():
            d = Data(
                pos=torch.tensor(row.positions, dtype=torch.float32),
                z=torch.tensor(row.numbers, dtype=torch.long),
            )
            row_data = row.data
            if "energy" in row_data:
                d.energy = torch.tensor(row_data["energy"], dtype=torch.float32).view(
                    -1
                )
            if "forces" in row_data:
                d.forces = torch.tensor(
                    np.asarray(row_data["forces"]), dtype=torch.float32
                )
            data_list.append(d)

    if max_samples is not None and len(data_list) > max_samples:
        data_list = random.sample(data_list, max_samples)

    return data_list
