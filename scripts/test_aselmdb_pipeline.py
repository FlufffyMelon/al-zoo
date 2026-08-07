"""End-to-end check of the aselmdb (materials) data path.

Reads real structures through both AseLmdbDataset and AseLmdbEnv, batches them
the way GOLF does, and runs a small EquiformerV3MVE over the result.

    python scripts/test_aselmdb_pipeline.py --db-path /path/to/aselmdb_uncorrected_total_energy

Needs the dataset on disk; no DFT workers or GPUs.
"""

import argparse
import os
import sys

import torch
from torch_geometric.data import Batch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GOLF.data import AseLmdbDataset  # noqa: E402
from GOLF.env import AseLmdbEnv  # noqa: E402
from GOLF.models import EquiformerV3MVE  # noqa: E402

# The materials pipeline is eV end to end; nothing is rescaled.
ENERGY_SCALE = 1.0

MODEL_KWARGS = dict(
    use_pbc=True,
    use_pbc_single=True,
    otf_graph=True,
    regress_forces=True,
    regress_stress=False,
    direct_prediction=False,
    max_neighbors=20,
    max_radius=5.0,
    num_radial_basis=8,
    num_layers=2,
    num_channels=32,
    attn_hidden_channels=16,
    num_heads=4,
    attn_alpha_channels=16,
    attn_value_channels=8,
    ffn_hidden_channels=32,
    lmax=2,
    mmax=2,
    attn_grid_resolution_list=[10, 6],
    ffn_grid_resolution_list=[10, 10],
    edge_channels=32,
    gradient_checkpointing_block_list=[0, 0],
    avg_num_nodes=1,
    return_energy_variance=False,
    return_force_variance=True,
)


def check_data(data, label):
    assert data.cell.shape == (1, 3, 3), f"{label}: cell {tuple(data.cell.shape)}"
    assert data.pbc.shape == (1, 3), f"{label}: pbc {tuple(data.pbc.shape)}"
    assert data.natoms.shape == (1,), f"{label}: natoms {tuple(data.natoms.shape)}"
    assert data.pos.shape == (int(data.natoms[0]), 3), f"{label}: pos"
    assert data.forces.shape == data.pos.shape, f"{label}: forces"
    assert data.energy.shape == (1,), f"{label}: energy"
    assert torch.det(data.cell[0]).abs() > 0, f"{label}: degenerate cell"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", required=True)
    parser.add_argument("--n", type=int, default=4, help="structures to batch")
    args = parser.parse_args()

    # 1. Dataset path (used for baseline pretraining and GOLF eval).
    dataset = AseLmdbDataset(
        db_path=args.db_path,
        energy_scale=ENERGY_SCALE,
        force_scale=ENERGY_SCALE,
    )
    print(f"AseLmdbDataset: {len(dataset)} structures")
    assert len(dataset) > 0

    samples = [dataset[i] for i in range(args.n)]
    for i, data in enumerate(samples):
        check_data(data, f"dataset[{i}]")
    print("PASS  dataset Data objects have z/pos/energy/forces/cell/pbc/natoms")

    counts = [int(d.natoms[0]) for d in samples]
    elements = sorted({int(z) for d in samples for z in d.z})
    print(f"      natoms={counts} elements={elements}")

    # Energies must be raw eV, not Hartree. MPTrj uncorrected total energies sit
    # around -3 to -9 eV/atom; in Hartree the same numbers would be ~27x smaller,
    # so per-atom magnitude is a direct unit check.
    energies = torch.cat([d.energy for d in samples])
    per_atom = torch.tensor(
        [float(d.energy) / int(d.natoms[0]) for d in samples]
    )
    print(
        f"      energy (eV) min={energies.min():.3f} max={energies.max():.3f}; "
        f"per-atom {per_atom.min():.3f}..{per_atom.max():.3f} eV/atom"
    )
    assert per_atom.abs().min() > 0.5, (
        f"per-atom energies {per_atom.tolist()} look too small for eV - "
        "is something still converting to Hartree?"
    )

    # 1b. Element references must shrink the composition-driven spread in the
    #     energy target, which is the whole point of subtracting them.
    n_stat = min(256, len(dataset))
    referenced = AseLmdbDataset(
        db_path=args.db_path,
        energy_scale=ENERGY_SCALE,
        force_scale=ENERGY_SCALE,
        element_references=True,
    )
    raw_per_atom = torch.tensor(
        [float(dataset[i].energy) / int(dataset[i].natoms[0]) for i in range(n_stat)]
    )
    ref_per_atom = torch.tensor(
        [
            float(referenced[i].energy) / int(referenced[i].natoms[0])
            for i in range(n_stat)
        ]
    )
    print(
        f"      per-atom energy std over {n_stat}: "
        f"raw={raw_per_atom.std():.4f} referenced={ref_per_atom.std():.4f} eV"
    )
    assert ref_per_atom.std() < raw_per_atom.std(), (
        "element references did not reduce energy spread"
    )
    # Forces are untouched by referencing (a constant per-element offset has no
    # position derivative).
    assert torch.allclose(dataset[0].forces, referenced[0].forces)
    print("PASS  element references shrink energy spread, leave forces untouched")

    # 1c. The DataLoader forks workers that inherit open LMDB handles.
    from torch_geometric.loader import DataLoader

    loader = DataLoader(referenced, batch_size=2, num_workers=2)
    seen = 0
    for i, b in enumerate(loader):
        seen += b.num_graphs
        if i >= 3:
            break
    assert seen > 0
    print(f"PASS  DataLoader with num_workers=2 yields batches ({seen} structures)")

    # 2. Env path (used for GOLF rollouts and the replay buffer).
    env = AseLmdbEnv(db_path=args.db_path, n_parallel=args.n, shuffle=False)
    print(f"AseLmdbEnv: db_length={env.get_db_length()}")
    assert env.get_db_length() == len(dataset), "env and dataset disagree on length"
    assert env.txn is None, "aselmdb env should have no lmdb txn"

    env_batch = env.reset()
    assert env_batch.num_graphs == args.n, env_batch.num_graphs
    for i in range(args.n):
        check_data(env_batch[i], f"env[{i}]")
    print("PASS  AseLmdbEnv.reset() yields the same field layout")

    # 3. Batched forward through the MVE model.
    batch = Batch.from_data_list(samples)
    assert batch.cell.shape == (args.n, 3, 3), tuple(batch.cell.shape)
    assert batch.natoms.shape == (args.n,), tuple(batch.natoms.shape)

    torch.manual_seed(0)
    model = EquiformerV3MVE(**MODEL_KWARGS)
    energy, forces, _, force_variance = model(batch.clone())

    n_atoms_total = sum(counts)
    assert energy.shape == (args.n,), tuple(energy.shape)
    assert forces.shape == (n_atoms_total, 3), tuple(forces.shape)
    assert force_variance.shape == (n_atoms_total,), tuple(force_variance.shape)
    assert torch.isfinite(forces).all() and torch.isfinite(energy).all()
    assert torch.all(force_variance > 0)
    print("PASS  EquiformerV3MVE forward over real MPTrj structures")
    print(
        f"      |F| mean={forces.norm(dim=-1).mean():.4f} "
        f"var mean={force_variance.mean():.4e}"
    )

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
