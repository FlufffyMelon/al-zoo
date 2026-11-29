"""Smoke test for the force branch of DimeNetPlusPlusLLPR (docs/llpr_forces.md).

Runs the trained baseline on real molecules from the training LMDB. It checks the
algebra, not the physics — but it has to use a trained checkpoint: DimeNet's
output blocks zero-initialise their last linear layer, so a freshly constructed
model has P_dense identically zero and every gradient below would be trivially
zero.

Checks:

  1. The feature Jacobian J = df/dr satisfies the chain-rule identity
     F_ia = -sum_k (dE/df_k) J[k,i,a]. This is exact, so it is a hard test of
     the Jacobian implementation.
  2. The vmapped path (--jacobian-chunk-size 0) and the plain loop (1) agree.
     torch_scatter has no batching rule for every op, so the vmapped path is the
     one that can silently fail on a different torch build.
  3. Covariance accumulation is symmetric PSD, Cholesky succeeds, sigma has the
     right shape and is strictly positive.
  4. alpha_F reproduces sqrt(<r^2>/<sigma^2>) and rescales sigma linearly.
"""
import argparse
import time

import numpy as np
import torch
from torch_geometric.data import Batch

from GOLF.models import DimeNetPlusPlusLLPR
from GOLF.utils.training_utils import load_checkpoint_with_remapping
from scripts.utils.llpr_fit_eval import _db_length, _open_lmdb, read_lmdb


def load_batches(db_path, n_mols, n_batches, device, seed=0):
    """Real molecules from the training LMDB.

    Randomly generated geometries are a trap here: a dense random box has no
    valid neighbour graph, DimeNet returns a constant energy, and every gradient
    below is trivially zero — which makes all the identities pass vacuously.
    """
    rng = np.random.default_rng(seed)
    env = _open_lmdb(db_path)
    with env.begin() as txn:
        n = _db_length(txn, env)
    env.close()
    idx = rng.choice(n, size=n_mols * n_batches, replace=False) + 1
    samples = read_lmdb(db_path, idx)
    return [
        Batch.from_data_list(samples[i : i + n_mols]).to(device)
        for i in range(0, len(samples), n_mols)
    ]


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db-path",
                   default="data/train_large_fn10.lmdb")
    p.add_argument("--checkpoint",
                   default="checkpoints/"
                           "dimenet-baseline/full_cp_epoch_500_nnp")
    p.add_argument("--n-mols", type=int, default=4)
    p.add_argument("--node-latent-dim", type=int, default=50)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[smoke] device={device} torch={torch.__version__}")

    model = DimeNetPlusPlusLLPR(
        node_latent_dim=args.node_latent_dim,
        hidden_channels=256, num_blocks=6, int_emb_size=64, basis_emb_size=8,
        out_emb_channels=256, num_spherical=7, num_radial=6,
        envelope_exponent=5, num_before_skip=1, num_after_skip=2,
        num_output_layers=3, cutoff=5.0, regress_forces=True, use_pbc=False,
        otf_graph=True,
    )
    load_checkpoint_with_remapping(model, args.checkpoint, map_location="cpu")
    model = model.to(device).eval()
    K = args.node_latent_dim

    batches = load_batches(args.db_path, args.n_mols, 4, device)
    batch = batches[0]
    print(f"[smoke] batch: {args.n_mols} molecules, {batch.pos.shape[0]} atoms")

    # --- 1. chain-rule identity ------------------------------------------- #
    batch.pos.requires_grad_(True)
    energy = model._forward(batch)
    f = model._last_f
    print(f"[smoke] edges={batch.edge_index.shape[1]} "
          f"energy={energy.detach().cpu().numpy()}")
    check("features respond to positions", bool(f.abs().sum() > 0))
    forces = -torch.autograd.grad(
        energy, batch.pos, grad_outputs=torch.ones_like(energy),
        retain_graph=True,
    )[0]
    # h = dE/df, one row per molecule
    h = torch.autograd.grad(
        energy, f, grad_outputs=torch.ones_like(energy), retain_graph=True
    )[0]
    J_loop = model._feature_jacobian(f, batch.pos, chunk_size=1)
    check("jacobian shape", tuple(J_loop.shape) == (K, batch.pos.shape[0], 3),
          str(tuple(J_loop.shape)))

    scale = forces.abs().max().item()
    check("forces are non-trivial", scale > 0, f"|F|max {scale:.3e}")
    check("jacobian is non-trivial", J_loop.abs().max().item() > 0)

    h_atom = h[batch.batch]                       # (n_atoms, K)
    forces_from_J = -torch.einsum("ik,kia->ia", h_atom, J_loop)
    # Relative L2 rather than max-abs: the two sides sum the same terms in
    # different orders through a deep float32 graph, so single components drift
    # by ~1e-4 while any real indexing/sign error would be O(1).
    rel_l2 = ((forces_from_J - forces).norm() / forces.norm()).item()
    check("chain rule F = -h.J", rel_l2 < 1e-3,
          f"relative L2 {rel_l2:.3e}, max abs err "
          f"{(forces_from_J - forces).abs().max().item():.3e}, "
          f"|F|max {scale:.3e}")

    # --- 2. vmapped vs loop ------------------------------------------------ #
    t0 = time.time()
    J_vmap = model._feature_jacobian(f, batch.pos, chunk_size=0)
    t_vmap = time.time() - t0
    t0 = time.time()
    _ = model._feature_jacobian(f, batch.pos, chunk_size=1)
    t_loop = time.time() - t0
    d = (J_vmap - J_loop).abs().max().item()
    rel = ((J_vmap - J_loop).norm() / J_loop.norm()).item()
    # Same reasoning as the chain-rule check: vmap reorders the reductions, so
    # float32 rounding differs. A missing batching rule would not be subtle.
    check("vmap == loop", rel < 1e-4,
          f"relative L2 {rel:.3e}, max diff {d:.3e}, "
          f"|J|max {J_loop.abs().max().item():.3e}")
    print(f"[smoke] jacobian timing: vmap {t_vmap:.3f}s vs loop {t_loop:.3f}s "
          f"({t_loop / max(t_vmap, 1e-9):.1f}x)")

    # --- 3. covariance / cholesky / sigma ---------------------------------- #
    model.reset_force_covariance()
    for b in batches[1:]:
        model.accumulate_force_covariance(b)
    C = model.ll_force_covariance
    check("C_F non-zero", C.abs().max().item() > 0)
    asym = (C - C.T).abs().max().item()
    ev = torch.linalg.eigvalsh(0.5 * (C + C.T))
    check("C_F symmetric", asym < 1e-8 * C.abs().max().item(), f"asym {asym:.3e}")
    check("C_F PSD", ev.min().item() > -1e-8 * ev.max().item(),
          f"eig range [{ev.min().item():.3e}, {ev.max().item():.3e}]")
    print(f"[smoke] C_F rank(tol 1e-10) = "
          f"{int((ev > ev.max() * 1e-10).sum())}/{K}")

    model.compute_force_cholesky()
    print(f"[smoke] force regularizer r = {model.ll_force_regularizer.item():.1e}")

    e, fo, sigma = model.predict_with_force_uncertainty(batch)
    check("sigma shape", tuple(sigma.shape) == tuple(batch.pos.shape),
          str(tuple(sigma.shape)))
    check("sigma positive", bool((sigma > 0).all()),
          f"min {sigma.min().item():.3e}")
    per_atom = model.per_atom_force_uncertainty(sigma)
    check("per-atom sigma shape", tuple(per_atom.shape) == (batch.pos.shape[0],))

    # --- 4. alpha_F calibration -------------------------------------------- #
    resid = (fo - batch.forces).reshape(-1)
    raw = sigma.reshape(-1)
    model.calibrate_force_multiplier(resid, raw, distributed=False)
    alpha = model.ll_force_multiplier.item()
    expected = torch.sqrt((resid.double() ** 2 / raw.double() ** 2).mean()).item()
    check("alpha_F == sqrt(<r^2/sigma^2>)", abs(alpha - expected) < 1e-5 * expected,
          f"{alpha:.6g} vs {expected:.6g}")

    _, _, sigma2 = model.predict_with_force_uncertainty(batch)
    rescale = (sigma2 / sigma).mean().item()
    check("sigma scales by alpha_F", abs(rescale - alpha) < 1e-4 * alpha,
          f"ratio {rescale:.6g}")

    print("[smoke] all force-LLPR checks passed")


if __name__ == "__main__":
    main()
