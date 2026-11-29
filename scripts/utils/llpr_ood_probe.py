"""Does the LLPR sigma react to distribution shift at all?

The in-distribution test set gives sigma no epistemic signal to detect (train and
test errors are identical). This probe distorts test geometries by a controlled
amount and checks whether sigma grows monotonically with the distortion. If it
does, the LLPR machinery works and the earlier evaluation was simply measured on
data with no epistemic content; if it does not, the estimator itself is broken.

Also dumps the pooled per-atom embedding P_dense (pre-MLP, node_latent_dim) so
the alternative feature choice can be evaluated offline.
"""
import argparse
import os

import numpy as np
import torch

from GOLF.models import DimeNetPlusPlusLLPR
from GOLF.utils.training_utils import load_checkpoint_with_remapping

from llpr_fit_eval import _open_lmdb, _db_length, read_lmdb, _iter_batches


@torch.no_grad()
def collect(model, samples, batch_size, device, noise=0.0, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    f_all, pd_all, n_all, ep_all, et_all = [], [], [], [], []
    for batch in _iter_batches(samples, batch_size, device):
        if noise > 0:
            batch.pos = batch.pos + noise * torch.randn(
                batch.pos.shape, generator=g
            ).to(device)
        energy = model._forward(batch).detach()
        f_all.append(model._last_f.detach().cpu().numpy())
        # pooled per-atom embedding, the metatrain-style extensive feature
        from torch_scatter import scatter
        pd_all.append(scatter(model.atom_embeddings, batch.batch, dim=0).detach().cpu().numpy())
        n_all.append(torch.bincount(batch.batch).cpu().numpy())
        ep_all.append(energy.cpu().numpy())
        et_all.append(batch.energy.cpu().numpy())
    return [np.concatenate(a) for a in (f_all, pd_all, n_all, ep_all, et_all)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--train-db", required=True)
    p.add_argument("--test-db", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n-cov", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise-levels", type=float, nargs="+",
                   default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.5])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    env = _open_lmdb(args.train_db)
    with env.begin() as txn:
        n_train = _db_length(txn, env)
    env.close()
    cov_idx = rng.permutation(n_train)[: args.n_cov] + 1
    cov_s = read_lmdb(args.train_db, cov_idx)
    test_s = read_lmdb(args.test_db, None)
    print(f"[ood] cov={len(cov_s)} test={len(test_s)}")

    model = DimeNetPlusPlusLLPR(
        node_latent_dim=50, hidden_channels=256, num_blocks=6, int_emb_size=64,
        basis_emb_size=8, out_emb_channels=256, num_spherical=7, num_radial=6,
        envelope_exponent=5, num_before_skip=1, num_after_skip=2,
        num_output_layers=3, cutoff=5.0, regress_forces=True, use_pbc=False,
        otf_graph=True,
    )
    load_checkpoint_with_remapping(model, args.checkpoint, map_location="cpu")
    model = model.to(device).eval()

    out = {}
    f, pd, n, ep, et = collect(model, cov_s, args.batch_size, device)
    out["cov_f"], out["cov_pd"], out["cov_n"] = f, pd, n
    out["cov_epred"], out["cov_etrue"] = ep, et
    print(f"[ood] cov f{f.shape} pd{pd.shape}")

    for lvl in args.noise_levels:
        f, pd, n, ep, et = collect(model, test_s, args.batch_size, device,
                                   noise=lvl, seed=int(lvl * 1000))
        tag = f"noise{lvl:g}"
        out[f"{tag}_f"], out[f"{tag}_pd"], out[f"{tag}_n"] = f, pd, n
        out[f"{tag}_epred"], out[f"{tag}_etrue"] = ep, et
        print(f"[ood] {tag}: |E-E0| mean={np.abs(ep - et).mean():.5f} eV")

    out["noise_levels"] = np.array(args.noise_levels)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.savez_compressed(args.output, **out)
    print(f"[ood] wrote {args.output}")


if __name__ == "__main__":
    main()
