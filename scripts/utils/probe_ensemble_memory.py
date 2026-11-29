"""Measure peak GPU memory of DimeNetPlusPlusEnsembleHeads vs (num_heads, batch_size).

The nabla-large ensemble baseline OOMs on 80 GiB A100s at both batch_size 64 and
32. The OOM message reports ~76 GiB allocated in both cases, but that figure is
just how full the card was when the *next* allocation failed -- it is not the
run's requirement, so it says nothing about how the footprint scales. This probe
measures the requirement directly.

Each head runs its own `torch.autograd.grad(..., create_graph=True)` through the
shared backbone, so the second-order graphs should make peak memory grow roughly
linearly in num_heads at fixed batch_size. Confirming that (and finding where the
curve crosses 80 GiB) tells us whether a smaller batch can ever fit or whether
the per-head backward has to be restructured.

Runs several steps per configuration so a cross-step leak would show up as a
peak that keeps climbing after step 1.
"""

import argparse
import itertools
import json

import torch
from torch_geometric.loader import DataLoader

from GOLF.data import LMDBInMemoryDataset
from GOLF.models import DimeNetPlusPlusEnsembleHeads

# Mirrors configs/model/dimenetplusplus_ensemble_heads.yaml exactly.
MODEL_KWARGS = dict(
    node_latent_dim=50,
    hidden_channels=256,
    num_blocks=6,
    int_emb_size=64,
    basis_emb_size=8,
    out_emb_channels=256,
    num_spherical=7,
    num_radial=6,
    envelope_exponent=5,
    num_before_skip=1,
    num_after_skip=2,
    num_output_layers=3,
    cutoff=5.0,
    regress_forces=True,
    use_pbc=False,
    otf_graph=True,
)

MiB = 1024**2


def run_config(batches, num_heads, batch_size, steps):
    """Return per-step peak memory in MiB, or the string 'OOM'."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = DimeNetPlusPlusEnsembleHeads(num_heads=num_heads, **MODEL_KWARGS).cuda()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    peaks = []
    try:
        for step in range(steps):
            batch = batches[step % len(batches)].clone().cuda()
            torch.cuda.reset_peak_memory_stats()

            energy, forces, _, force_variance = model(batch)
            # Stand-in for the real objective (MSE energy + NLL forces). The NLL
            # only adds elementwise ops on tensors that already exist, so it does
            # not change the peak; what matters is that both the energy and the
            # force path reach the loss.
            loss = (energy - batch.energy).pow(2).mean() + (
                forces - batch.forces
            ).pow(2).mean() + force_variance.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            peaks.append(round(torch.cuda.max_memory_allocated() / MiB, 1))
    except torch.cuda.OutOfMemoryError:
        peaks.append("OOM")

    del model, optimizer
    torch.cuda.empty_cache()
    return peaks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db-path",
        default="data/train_large_fn10.lmdb",
    )
    parser.add_argument("--heads", type=int, nargs="+", default=[1, 2, 3, 5])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"capacity: {torch.cuda.get_device_properties(0).total_memory / MiB:.0f} MiB")

    dataset = LMDBInMemoryDataset(db_path=args.db_path, energy_scale=1.0, force_scale=1.0)
    print(f"dataset: {len(dataset)} conformations")

    results = {}
    for batch_size in args.batch_sizes:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        batches = [b for b, _ in zip(loader, range(args.steps))]
        atoms = [int(b.pos.shape[0]) for b in batches]
        print(f"\nbatch_size={batch_size}  atoms per batch: {atoms}")

        for num_heads in args.heads:
            peaks = run_config(batches, num_heads, batch_size, args.steps)
            results[f"bs{batch_size}_h{num_heads}"] = peaks
            print(f"  heads={num_heads}: peak MiB per step = {peaks}", flush=True)

    print("\nJSON:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
