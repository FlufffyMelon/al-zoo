"""Smoke test for the EquiformerV3 MVE actor on periodic data.

Runs the full chain the GOLF loop depends on — model -> ActorMVE -> MVEOracle —
on synthetic periodic structures, so it needs no dataset and no DFT workers.

    python scripts/test_equiformer_v3_mve.py

Requires fairchem-core, e3nn, torch_geometric and torch_scatter (see
requirements.txt). Runs on CPU.
"""

import os
import sys

import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GOLF.GOLF_actor import ActorMVE  # noqa: E402
from GOLF.models import EquiformerV3MVE  # noqa: E402
from GOLF.uncertainty.surrogate_oracles import MVEOracle  # noqa: E402
from GOLF.uncertainty.thresholding import FixedThreshold  # noqa: E402

# Small enough to run on CPU in seconds; architecture flags mirror
# configs/model/equiformer_v3_mve.yaml.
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


def make_crystal(n_cells: int = 2, lattice: float = 5.43, seed: int = 0) -> Data:
    """A jittered diamond-cubic silicon cell, in the field layout GOLF produces."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    positions = []
    for i in range(n_cells):
        for j in range(n_cells):
            for k in range(n_cells):
                offset = torch.tensor([i, j, k], dtype=torch.float)
                positions.append((basis + offset) / n_cells)
    frac = torch.cat(positions, dim=0)
    frac = frac + 0.01 * torch.randn(frac.shape, generator=g)

    cell_len = lattice * n_cells
    data = Data(
        z=torch.full((frac.shape[0],), 14, dtype=torch.long),
        pos=frac * cell_len,
    )
    # [1, 3, 3] so PyG batching yields [batch_size, 3, 3].
    data.cell = (torch.eye(3) * cell_len).view(1, 3, 3)
    data.pbc = torch.tensor([True, True, True]).view(1, 3)
    data.natoms = torch.tensor([data.pos.shape[0]], dtype=torch.long)
    return data


def main() -> int:
    torch.manual_seed(0)

    molecules = [make_crystal(seed=s) for s in range(3)]
    batch = Batch.from_data_list(molecules)
    n_atoms_total = batch.pos.shape[0]
    n_graphs = len(molecules)

    print(f"batch: {n_graphs} structures, {n_atoms_total} atoms")
    assert batch.cell.shape == (n_graphs, 3, 3), (
        f"cell batched to {tuple(batch.cell.shape)}, expected {(n_graphs, 3, 3)}"
    )
    assert batch.pbc.shape == (n_graphs, 3), tuple(batch.pbc.shape)
    assert batch.natoms.shape == (n_graphs,), tuple(batch.natoms.shape)
    print("PASS  cell/pbc/natoms batch to [B,3,3] / [B,3] / [B]")

    # use_pbc_single indexes the Batch back into per-graph Data. Attributes added
    # after collation silently vanish here, which is why the env sets them.
    single = batch[0]
    for key in ("natoms", "cell", "pbc"):
        assert getattr(single, key, None) is not None, (
            f"{key} lost when indexing Batch back to Data (use_pbc_single would fail)"
        )
    assert len(single.natoms) == 1, tuple(single.natoms.shape)
    print("PASS  natoms/cell/pbc survive Batch -> Data indexing")

    model = EquiformerV3MVE(**MODEL_KWARGS)

    # 1. Raw model contract: the 4-tuple ActorMVE unpacks.
    energy, forces, energy_variance, force_variance = model(batch.clone())
    assert energy.shape == (n_graphs,), tuple(energy.shape)
    assert forces.shape == (n_atoms_total, 3), tuple(forces.shape)
    assert force_variance.shape == (n_atoms_total,), tuple(force_variance.shape)
    assert energy_variance.shape == (n_atoms_total,), tuple(energy_variance.shape)
    print("PASS  model returns (energy, forces, energy_var, force_var) with right shapes")

    # NLLLossMVE divides by the variance, so it must be strictly positive.
    assert torch.all(force_variance > 0), "force variance must be > 0 for NLLLossMVE"
    assert torch.isfinite(forces).all(), "non-finite forces"
    print("PASS  force variance strictly positive, forces finite")

    # 2. Gradient forces must survive being called inside no_grad(), which is how
    #    the actor runs at inference.
    with torch.no_grad():
        _, forces_nograd, _, _ = model(batch.clone())
    assert torch.isfinite(forces_nograd).all(), "forces are non-finite under no_grad"
    assert forces_nograd.abs().sum() > 0, "forces collapsed to zero under no_grad"
    print("PASS  gradient forces survive torch.no_grad()")

    # 3. Actor integration, including the force_variance -> forces_variance rename.
    actor = ActorMVE(nnp=model, forces_norm_limit=10.0, device=torch.device("cpu"))
    output = actor(batch.clone(), train=False)
    for key in ("energy", "forces", "energy_variance", "forces_variance"):
        assert key in output, f"actor output missing {key!r}"
    print("PASS  ActorMVE emits energy/forces/energy_variance/forces_variance")

    # 4. Surrogate oracle: per-molecule flags for the active-learning loop.
    oracle = MVEOracle(
        model=actor,
        force_threshold_strategy=FixedThreshold(threshold=1e-8),
        verbose=False,
    )
    info = {"env_steps": [0] * n_graphs}
    flags = oracle.should_calculate_dft(
        selected_actions=output,
        previous_molecules=molecules,
        molecules=molecules,
        info=info,
    )
    assert len(flags) == n_graphs, f"{len(flags)} flags for {n_graphs} molecules"
    print(f"PASS  MVEOracle returns {n_graphs} per-molecule flags: {list(flags)}")

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
