"""Dump LLPR last-layer features + predictions so the uncertainty estimator can be
debugged offline (no GPU needed for the analysis itself).

Writes a single .npz with, for each split (cov / cal / test):
  f          (N, K)  last-layer features, *unnormalised*
  n_atoms    (N,)
  e_pred     (N,)    predicted total energy [eV]
  e_true     (N,)    reference total energy [eV]

The covariance/Cholesky/sigma variants are then explored by llpr_analyze.py.
"""
import argparse
import os

import numpy as np
import torch

from GOLF.models import DimeNetPlusPlusLLPR
from GOLF.utils.training_utils import load_checkpoint_with_remapping

from llpr_fit_eval import _open_lmdb, _db_length, read_lmdb, _iter_batches


@torch.no_grad()
def dump_split(model, samples, batch_size, device):
    f_all, n_all, ep_all, et_all = [], [], [], []
    for batch in _iter_batches(samples, batch_size, device):
        energy = model._forward(batch).detach()
        f = model._last_f.detach()
        n_atoms = torch.bincount(batch.batch)
        f_all.append(f.cpu().numpy())
        n_all.append(n_atoms.cpu().numpy())
        ep_all.append(energy.cpu().numpy())
        et_all.append(batch.energy.cpu().numpy())
    return (
        np.concatenate(f_all),
        np.concatenate(n_all),
        np.concatenate(ep_all),
        np.concatenate(et_all),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--train-db", required=True)
    p.add_argument("--test-db", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n-cov", type=int, default=10000)
    p.add_argument("--n-cal", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--node-latent-dim", type=int, default=50)
    p.add_argument("--hidden-channels", type=int, default=256)
    p.add_argument("--num-blocks", type=int, default=6)
    p.add_argument("--int-emb-size", type=int, default=64)
    p.add_argument("--basis-emb-size", type=int, default=8)
    p.add_argument("--out-emb-channels", type=int, default=256)
    p.add_argument("--num-spherical", type=int, default=7)
    p.add_argument("--num-radial", type=int, default=6)
    p.add_argument("--envelope-exponent", type=int, default=5)
    p.add_argument("--num-before-skip", type=int, default=1)
    p.add_argument("--num-after-skip", type=int, default=2)
    p.add_argument("--num-output-layers", type=int, default=3)
    p.add_argument("--cutoff", type=float, default=5.0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    env = _open_lmdb(args.train_db)
    with env.begin() as txn:
        n_train = _db_length(txn, env)
    env.close()

    # Disjoint covariance / calibration splits (metatrain calibrates on a held-out
    # validation set, not on the covariance set).
    perm = rng.permutation(n_train) + 1
    cov_idx = perm[: args.n_cov]
    cal_idx = perm[args.n_cov : args.n_cov + args.n_cal]

    print(f"[diag] reading cov={len(cov_idx)} cal={len(cal_idx)} of {n_train}")
    cov_s = read_lmdb(args.train_db, cov_idx)
    cal_s = read_lmdb(args.train_db, cal_idx)
    test_s = read_lmdb(args.test_db, None)
    print(f"[diag] cov={len(cov_s)} cal={len(cal_s)} test={len(test_s)}")

    model = DimeNetPlusPlusLLPR(
        node_latent_dim=args.node_latent_dim,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        int_emb_size=args.int_emb_size,
        basis_emb_size=args.basis_emb_size,
        out_emb_channels=args.out_emb_channels,
        num_spherical=args.num_spherical,
        num_radial=args.num_radial,
        envelope_exponent=args.envelope_exponent,
        num_before_skip=args.num_before_skip,
        num_after_skip=args.num_after_skip,
        num_output_layers=args.num_output_layers,
        cutoff=args.cutoff,
        regress_forces=True,
        use_pbc=False,
        otf_graph=True,
    )
    load_checkpoint_with_remapping(model, args.checkpoint, map_location="cpu")
    model = model.to(device).eval()

    out = {}
    for tag, samples in [("cov", cov_s), ("cal", cal_s), ("test", test_s)]:
        f, n, ep, et = dump_split(model, samples, args.batch_size, device)
        out[f"{tag}_f"] = f
        out[f"{tag}_n"] = n
        out[f"{tag}_epred"] = ep
        out[f"{tag}_etrue"] = et
        print(f"[diag] {tag}: f{f.shape} |err| mean={np.abs(ep - et).mean():.6f} eV")

    # Last linear layer weights: energy = w . f + b (sanity check on linearity).
    last = list(model.regr_or_cls_nn)[-1]
    out["w_last"] = last.weight.detach().cpu().numpy()
    out["b_last"] = last.bias.detach().cpu().numpy()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.savez_compressed(args.output, **out)
    print(f"[diag] wrote {args.output}")


if __name__ == "__main__":
    main()
