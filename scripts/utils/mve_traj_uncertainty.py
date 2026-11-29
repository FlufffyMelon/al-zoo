"""Uncertainty profile of the dual-head MVE model along its OWN optimisation
trajectories.

The static check (mve_sigma_correlation.py) scores sigma against the true error
on a labelled test set. That answers "is the estimator intact" but not "is the
signal useful for acquisition" -- and those came apart badly once before:
[llpr-forces] scored Spearman 0.691 on the static set and then bought 0.15 pp in
active learning against a ~0.4 pp noise floor, because sigma_F barely moved
along the model's own rollouts. Ranking quality on a held-out set does not
predict acquisition value when the signal is flat over the distribution actually
being sampled. This script measures that distribution.

Drives the production LBFGSConformationOptimizer and records, per molecule, at
every optimisation step:

  * sigma_F  -- per-atom force uncertainty from the MVE force-variance head
  * sigma_E  -- per-molecule energy uncertainty, summed over atoms because the
                energy is a sum of per-atom contributions (same reduction as
                NLLLossMVE(target="energy"))
  * |F|      -- the model's own force RMS/max (the convergence signal)
  * drift    -- RMSD from the starting geometry, and the largest single-atom
                step, which is what identifies a conformation blowing apart

There is no DFT here, so no true error and hence no correlation: that comes from
mve_sigma_correlation.py on test_trajectories.lmdb.

Rollout, explosion analysis and the figure are imported from
llpr_traj_uncertainty.py -- only model construction and the uncertainty
extraction are MVE-specific.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOCAL_RANK", "0")

# Make the script runnable from any working directory. The LLPR sibling relies on
# its job wrapper exporting PYTHONPATH instead, which is why the first run of this
# one died on `ModuleNotFoundError: No module named 'GOLF'`. Both entries are
# needed: the repo root for `GOLF.*`, this directory for the llpr_* helpers below.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(PROJECT_ROOT), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.append(_p)

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
from torch_scatter import scatter  # noqa: E402

from GOLF.GOLF_actor import ActorMVE  # noqa: E402
from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402

from llpr_fit_eval import _db_length, _open_lmdb, read_lmdb  # noqa: E402
from llpr_traj_uncertainty import (  # noqa: E402
    EV_TO_MEV,
    explosion_report,
    make_figure,
    rollout,
)


def build_model(model_config, checkpoint, device):
    model = instantiate(OmegaConf.load(model_config))
    before = next(model.energy_variance_nn.parameters()).clone()
    load_checkpoint_with_remapping(model, checkpoint, map_location="cpu")
    # load_checkpoint_with_remapping matches on the "nnp." prefix and stays
    # silent when nothing matches, which would leave a randomly initialised
    # model producing plausible-looking garbage. Prove the weights moved.
    if torch.equal(before, next(model.energy_variance_nn.parameters())):
        raise SystemExit(
            f"[traj] checkpoint {checkpoint} changed no weights -- key prefixes "
            "did not match"
        )
    if not (model.return_energy_variance and model.return_force_variance):
        raise SystemExit(
            "[traj] this script needs BOTH heads; the model config has "
            f"return_energy_variance={model.return_energy_variance} "
            f"return_force_variance={model.return_force_variance}"
        )
    return model.to(device).eval()


def measure(model, states, device, cutoff=5.0):
    """Per-molecule sigma_F / sigma_E / |F| on the current geometries."""
    data_list = []
    for s in states:
        d = s.clone()
        d.pos = d.pos.detach()
        data_list.append(d)
    batch = Batch.from_data_list(data_list).to(device)

    # Not under no_grad: forces come from autograd through pos.
    energy, forces, energy_variance, force_variance = model(batch)

    n_mol = int(batch.batch.max().item()) + 1
    sigma_E = scatter(
        energy_variance, batch.batch, dim=0, dim_size=n_mol, reduce="sum"
    ).sqrt()
    sigma_F_atom = force_variance.sqrt()

    idx = batch.batch.cpu().numpy()
    sa = sigma_F_atom.detach().cpu().numpy() * EV_TO_MEV
    fn = forces.norm(dim=-1).detach().cpu().numpy()
    pos = batch.pos.detach().cpu().numpy()

    # Mean neighbours within the cutoff. A conformation that flies apart loses
    # its edges, which is worth recording next to the uncertainty: it is the
    # regime where a geometry stops being physical training data at all.
    neigh = np.empty(n_mol)
    for m in range(n_mol):
        p = pos[idx == m]
        dist = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        neigh[m] = (dist < cutoff).sum(axis=1).mean()

    return {
        "sigma_F_mean": np.array([sa[idx == m].mean() for m in range(n_mol)]),
        "sigma_F_max": np.array([sa[idx == m].max() for m in range(n_mol)]),
        "force_rms": np.array([np.sqrt((fn[idx == m] ** 2).mean())
                               for m in range(n_mol)]),
        "force_max": np.array([fn[idx == m].max() for m in range(n_mol)]),
        "sigma_E": sigma_E.detach().cpu().numpy() * EV_TO_MEV,
        "energy": energy.detach().cpu().numpy().reshape(-1),
        "n_neighbours": neigh,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model-config", required=True)
    p.add_argument("--db", required=True, help="initial conformations lmdb")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--n-molecules", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--max-iter", type=int, default=5)
    p.add_argument("--grad-threshold", type=float, default=1e-5)
    p.add_argument("--forces-norm-limit", type=float, default=10.0)
    p.add_argument("--explosion-jump", type=float, default=1.0,
                   help="max single-atom displacement in one step (A) that "
                        "counts as a conformation blowing apart")
    p.add_argument("--seed", type=int, default=42)
    # rollout() reads this for the LLPR measure path; unused here.
    p.add_argument("--jacobian-chunk-size", type=int, default=10,
                   help=argparse.SUPPRESS)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model_config, args.checkpoint, device)
    actor = ActorMVE(model, forces_norm_limit=args.forces_norm_limit, device=0)

    env = _open_lmdb(args.db)
    with env.begin() as txn:
        n_db = _db_length(txn, env)
    env.close()
    rng = np.random.default_rng(args.seed)
    n_take = min(args.n_molecules, n_db)
    idx = np.sort(rng.choice(n_db, size=n_take, replace=False)) + 1
    molecules = read_lmdb(args.db, idx)
    print(f"[traj] {len(molecules)} conformations from {args.db} (db has {n_db})",
          flush=True)

    chunks, dones = [], []
    for start in range(0, len(molecules), args.batch_size):
        chunk = molecules[start : start + args.batch_size]
        traj, done_at = rollout(model, actor, chunk, args, device,
                                measure_fn=measure)
        chunks.append(traj)
        dones.append(done_at)
        print(f"[traj] batch {start // args.batch_size}: {len(chunk)} confs, "
              f"converged {(done_at >= 0).sum()}/{len(chunk)}", flush=True)

    traj = {k: np.concatenate([c[k] for c in chunks], axis=1) for k in chunks[0]}
    done_at = np.concatenate(dones)
    steps = np.arange(traj["sigma_F_mean"].shape[0])

    np.savez_compressed(
        os.path.join(args.output_dir, "mve_traj_uncertainty.npz"),
        steps=steps, done_at=done_at, **traj)
    make_figure(steps, traj,
                os.path.join(args.output_dir, "mve_traj_uncertainty.png"))

    med_F = np.median(traj["sigma_F_mean"], axis=1)
    med_E = np.median(traj["sigma_E"], axis=1)
    # Between-molecule spread vs within-trajectory spread. If the first dominates
    # the signal picks WHICH conformation to send to DFT but says nothing about
    # WHEN along a trajectory -- that was the verdict for LLPR's sigma_F.
    within_F = np.median(traj["sigma_F_mean"].std(axis=0))
    between_F = float(traj["sigma_F_mean"].mean(axis=0).std())
    within_E = np.median(traj["sigma_E"].std(axis=0))
    between_E = float(traj["sigma_E"].mean(axis=0).std())

    summary = {
        "n_conformations": int(traj["sigma_F_mean"].shape[1]),
        "n_steps": int(args.n_steps),
        "converged_fraction": float((done_at >= 0).mean()),
        "sigma_F_median_first": float(med_F[0]),
        "sigma_F_median_last": float(med_F[-1]),
        "sigma_F_growth": float(med_F[-1] / med_F[0]),
        "sigma_E_median_first": float(med_E[0]),
        "sigma_E_median_last": float(med_E[-1]),
        "sigma_E_growth": float(med_E[-1] / med_E[0]),
        "sigma_F_between_over_within": float(between_F / max(within_F, 1e-30)),
        "sigma_E_between_over_within": float(between_E / max(within_E, 1e-30)),
        "force_rms_median_first": float(np.median(traj["force_rms"], axis=1)[0]),
        "force_rms_median_last": float(np.median(traj["force_rms"], axis=1)[-1]),
        "drift_median_last": float(np.median(traj["drift"], axis=1)[-1]),
        "n_drift_above_3A_final": int((traj["drift"][-1] > 3.0).sum()),
        "explosions": explosion_report(traj, args.explosion_jump),
        "profile": [
            {"step": int(s),
             "sigma_F_median": float(med_F[i]),
             "sigma_F_q25": float(np.percentile(traj["sigma_F_mean"][i], 25)),
             "sigma_F_q75": float(np.percentile(traj["sigma_F_mean"][i], 75)),
             "sigma_E_median": float(med_E[i]),
             "sigma_E_q25": float(np.percentile(traj["sigma_E"][i], 25)),
             "sigma_E_q75": float(np.percentile(traj["sigma_E"][i], 75)),
             "force_rms_median": float(np.median(traj["force_rms"][i])),
             "drift_median": float(np.median(traj["drift"][i]))}
            for i, s in enumerate(steps) if i % max(len(steps) // 20, 1) == 0
        ],
    }
    path = os.path.join(args.output_dir, "mve_traj_uncertainty.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n[traj] sigma_F median {med_F[0]:.4g} -> {med_F[-1]:.4g} meV/A "
          f"(x{med_F[-1] / med_F[0]:.3f})")
    print(f"[traj] sigma_E median {med_E[0]:.4g} -> {med_E[-1]:.4g} meV "
          f"(x{med_E[-1] / med_E[0]:.3f})")
    print(f"[traj] |F| RMS median {summary['force_rms_median_first']:.4g} -> "
          f"{summary['force_rms_median_last']:.4g} eV/A")
    print(f"[traj] between/within spread: sigma_F "
          f"{summary['sigma_F_between_over_within']:.2f}x, sigma_E "
          f"{summary['sigma_E_between_over_within']:.2f}x")
    print(f"[traj] explosions: {len(summary['explosions'])}")
    print(f"[saved] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
