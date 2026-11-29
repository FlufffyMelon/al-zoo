"""Per-conformation MVE uncertainty and TRUE error along reference optimisation
trajectories, kept with the trajectory id and step.

mve_sigma_correlation.py answers "does sigma rank errors across a labelled set"
and keeps only the pooled Spearman. That pools molecules with steps, and on our
own-rollout data sigma is ~95% a property of the molecule. To ask whether the
CHANGE of sigma along a trajectory tracks the change of the true error -- the
premise of a delta-sigma acquisition rule (sigma_t - sigma_0) -- the values have
to survive with their (trajectory, step) labels. This script writes exactly that.

test_trajectories.lmdb holds DFT optimisation trajectories stored contiguously,
each entry carrying moses_id / conformation_id / iteration; every step has DFT
energy and forces, so the true error is known at every conformation.

Output, one .npz per checkpoint, one row per conformation in LMDB order:
  lmdb_idx, moses_id, conformation_id, iteration, n_atoms,
  sigma_F_max, sigma_F_mean, sigma_E, err_F_mean, err_F_max, err_E
(sigma_E is zeros for the force-only MVE model.)
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import lmdb
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(Path(__file__).resolve().parent))

from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402

from llpr_fit_eval import read_lmdb  # noqa: E402
from mve_sigma_correlation import evaluate  # noqa: E402


def read_traj_meta(db_path, indices):
    """moses_id / conformation_id / iteration for the given 1-based LMDB keys."""
    env = lmdb.open(db_path, readonly=True, lock=False, subdir=False)
    meta = {"moses_id": [], "conformation_id": [], "iteration": []}
    with env.begin() as txn:
        for idx in indices:
            d = json.loads(zlib.decompress(txn.get(f"{idx}".encode("ascii"))))
            for k in meta:
                meta[k].append(int(d[k]))
    env.close()
    return {k: np.array(v, dtype=np.int64) for k, v in meta.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", required=True, metavar="LABEL=PATH")
    p.add_argument("--model-config", required=True)
    p.add_argument("--db", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = OmegaConf.load(args.model_config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[data] reading {args.db}", flush=True)
    data_list = [d for d in read_lmdb(args.db) if hasattr(d, "forces")]
    lmdb_idx = np.array([int(d.id) for d in data_list], dtype=np.int64)
    n_atoms = np.array([int(d.z.numel()) for d in data_list], dtype=np.int64)
    meta = read_traj_meta(args.db, lmdb_idx)
    n_traj = len({(m, c) for m, c in zip(meta["moses_id"], meta["conformation_id"])})
    print(f"[data] {len(data_list)} conformations, {n_traj} trajectories", flush=True)

    for spec in args.checkpoint:
        label, path = spec.split("=", 1)
        print(f"\n===== {label}  ({path})", flush=True)
        model = instantiate(cfg).to(device)
        # MVE carries a variance head; the ensemble of heads has none, its
        # variance comes from the extra readout heads (model.heads[1:]).
        probe = getattr(model, "force_variance_nn", None) or model.heads[-1]
        before = next(probe.parameters()).clone()
        load_checkpoint_with_remapping(model, path, map_location=device)
        # load_checkpoint_with_remapping stays silent when no key matches; a
        # randomly initialised variance head would make every number garbage.
        assert not torch.equal(before, next(probe.parameters())), (
            f"checkpoint {path} changed no weights -- key prefixes did not match")
        model.eval()

        r = evaluate(model, data_list, args.batch_size, device)
        # per-molecule max of the per-atom force error (evaluate keeps only the mean)
        bounds = np.concatenate([[0], np.cumsum(n_atoms)])
        err_F_max = np.maximum.reduceat(r["err_F_atom"], bounds[:-1])

        out = dict(lmdb_idx=lmdb_idx, n_atoms=n_atoms, **meta,
                   sigma_F_max=r["sigma_F_max"], sigma_F_mean=r["sigma_F_mean"],
                   sigma_E=r["sigma_E"], err_F_mean=r["err_F_mean"],
                   err_F_max=err_F_max, err_E=r["err_E"])
        np.savez_compressed(out_dir / f"{label}.npz", **out)
        print(f"[{label}] wrote {out_dir / (label + '.npz')}: "
              f"median sigma_F_max {np.median(r['sigma_F_max']):.3e}, "
              f"median err_F_mean {np.median(r['err_F_mean']):.3e}", flush=True)
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
