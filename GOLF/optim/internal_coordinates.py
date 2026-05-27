from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch


# Covalent radii (Angstrom) for Z=1..54 (index 0 unused).
_COVALENT_RADII = torch.tensor(
    [
        0.0,
        0.31,
        0.28,
        1.28,
        0.96,
        0.84,
        0.76,
        0.71,
        0.66,
        0.57,
        0.58,
        1.66,
        1.41,
        1.21,
        1.11,
        1.07,
        1.05,
        1.02,
        1.06,
        2.03,
        1.76,
        1.70,
        1.60,
        1.53,
        1.39,
        1.39,
        1.32,
        1.26,
        1.24,
        1.32,
        1.22,
        1.22,
        1.20,
        1.19,
        1.20,
        1.20,
        1.16,
        2.20,
        1.95,
        1.90,
        1.75,
        1.64,
        1.54,
        1.47,
        1.46,
        1.42,
        1.39,
        1.45,
        1.44,
        1.42,
        1.39,
        1.39,
        1.38,
        1.39,
        1.40,
    ],
    dtype=torch.float64,
)


@dataclass
class InternalTopology:
    bonds: List[Tuple[int, int]]
    angles: List[Tuple[int, int, int]]
    dihedrals: List[Tuple[int, int, int, int]]


def _safe_norm(vec: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.linalg.norm(vec) + eps


def detect_bonds(
    x: torch.Tensor,
    atomic_numbers: Optional[torch.Tensor],
    lambda_scale: float = 1.25,
    fallback_radius: float = 0.77,
) -> List[Tuple[int, int]]:
    n_atoms = x.shape[0]
    bonds: List[Tuple[int, int]] = []
    if atomic_numbers is None:
        radii = torch.full((n_atoms,), fallback_radius, dtype=x.dtype, device=x.device)
    else:
        z = atomic_numbers.to(dtype=torch.long, device=x.device)
        max_z = _COVALENT_RADII.numel() - 1
        z = torch.clamp(z, min=1, max=max_z)
        radii = _COVALENT_RADII.to(dtype=x.dtype, device=x.device)[z]

    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            rij = torch.linalg.norm(x[i] - x[j]).item()
            cutoff = lambda_scale * float(radii[i] + radii[j])
            if rij < cutoff:
                bonds.append((i, j))
    return bonds


def build_internal_topology(
    x: torch.Tensor,
    atomic_numbers: Optional[torch.Tensor],
    lambda_scale: float = 1.25,
    fallback_radius: float = 0.77,
) -> InternalTopology:
    bonds = detect_bonds(
        x=x,
        atomic_numbers=atomic_numbers,
        lambda_scale=lambda_scale,
        fallback_radius=fallback_radius,
    )
    neighbors = {i: set() for i in range(x.shape[0])}
    for i, j in bonds:
        neighbors[i].add(j)
        neighbors[j].add(i)

    angles: List[Tuple[int, int, int]] = []
    for j in range(x.shape[0]):
        neigh = sorted(neighbors[j])
        for a in range(len(neigh)):
            for b in range(a + 1, len(neigh)):
                i = neigh[a]
                k = neigh[b]
                angles.append((i, j, k))

    dihedrals_set = set()
    for j, k in bonds:
        left = neighbors[j] - {k}
        right = neighbors[k] - {j}
        for i in left:
            for l in right:
                if i == l:
                    continue
                dihedrals_set.add((i, j, k, l))
    dihedrals = sorted(dihedrals_set)
    return InternalTopology(bonds=bonds, angles=angles, dihedrals=dihedrals)


def internal_coordinates_from_topology(
    x_flat: torch.Tensor,
    topology: InternalTopology,
) -> torch.Tensor:
    x = x_flat.view(-1, 3)
    values = []
    eps = 1e-12

    for i, j in topology.bonds:
        values.append(torch.linalg.norm(x[i] - x[j]))

    for i, j, k in topology.angles:
        u = x[i] - x[j]
        v = x[k] - x[j]
        cos_theta = torch.dot(u, v) / (_safe_norm(u, eps) * _safe_norm(v, eps))
        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-8, 1.0 - 1e-8)
        values.append(torch.arccos(cos_theta))

    for i, j, k, l in topology.dihedrals:
        b1 = x[j] - x[i]
        b2 = x[k] - x[j]
        b3 = x[l] - x[k]

        n1 = torch.cross(b1, b2, dim=0)
        n2 = torch.cross(b2, b3, dim=0)

        b2n = _safe_norm(b2, eps)
        y = b2n * torch.dot(b1, n2)
        xnum = torch.dot(n1, n2)
        values.append(torch.atan2(y, xnum))

    if len(values) == 0:
        return torch.zeros(0, dtype=x_flat.dtype, device=x_flat.device)
    return torch.stack(values)


def jacobian_b_matrix(
    x_flat: torch.Tensor,
    topology: InternalTopology,
    vectorize: bool = False,
) -> torch.Tensor:
    if len(topology.bonds) + len(topology.angles) + len(topology.dihedrals) == 0:
        return torch.zeros((0, x_flat.numel()), dtype=x_flat.dtype, device=x_flat.device)

    x_var = x_flat.detach().clone().requires_grad_(True)
    return torch.autograd.functional.jacobian(
        lambda z: internal_coordinates_from_topology(z, topology),
        x_var,
        create_graph=False,
        vectorize=vectorize,
    )

