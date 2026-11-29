"""Force-uncertainty profile along NNP-driven optimisation trajectories.

The offline evaluation in llpr_fit_eval.py scores sigma on *reference* (DFT)
optimisation trajectories. That is the right place to measure correlation and
scale, because the ground-truth forces are known. It is not, however, the
setting the active-learning loop actually sees: there the geometries are
produced by the model relaxing a conformation on its own PES, and they drift
wherever the model's errors push them.

This script closes that gap. It drives the same LBFGSConformationOptimizer used
by the evaluate configs with a calibrated LLPR checkpoint, and records at every
optimisation step:

  * sigma_F  — per-atom force uncertainty (mean and max over the molecule)
  * sigma_E  — energy uncertainty, for comparison
  * |F|      — the model's own force RMS (the convergence signal)
  * drift    — RMSD from the starting geometry

There is no DFT here, so no true error and hence no correlation/scale: those
come from llpr_fit_eval.py on test_trajectories.lmdb.
"""
import argparse
import json
import os
from functools import partial

os.environ.setdefault("LOCAL_RANK", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

from GOLF.GOLF_actor import ActorLLPR  # noqa: E402
from GOLF.models import DimeNetPlusPlusLLPR  # noqa: E402
from GOLF.optim import LBFGS  # noqa: E402
from GOLF.optim.conformation_optimizers import LBFGSConformationOptimizer  # noqa: E402
from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402

from llpr_fit_eval import _db_length, _open_lmdb, read_lmdb  # noqa: E402

BLUE = "#4878b0"
RED = "#c44e52"
EV_TO_MEV = 1000.0


def build_model(checkpoint, device):
    model = DimeNetPlusPlusLLPR(
        node_latent_dim=50, hidden_channels=256, num_blocks=6, int_emb_size=64,
        basis_emb_size=8, out_emb_channels=256, num_spherical=7, num_radial=6,
        envelope_exponent=5, num_before_skip=1, num_after_skip=2,
        num_output_layers=3, cutoff=5.0, regress_forces=True, use_pbc=False,
        otf_graph=True,
    )
    # llpr_fit_eval.py saves the LLPR model's own state_dict (no 'nnp.' prefix),
    # which the remapping helper cannot match — it only looks for prefixed keys.
    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if any(k.startswith(("nnp.", "module.nnp.")) for k in state):
        load_checkpoint_with_remapping(model, checkpoint, map_location="cpu")
    else:
        model.load_state_dict(state)
        print(f"Loaded checkpoint from {checkpoint} (plain state_dict)")
    return model.to(device).eval()


def measure(model, states, device, chunk_size, cutoff=5.0):
    """Per-molecule sigma_F / sigma_E / |F| on the current geometries."""
    data_list = []
    for s in states:
        d = s.clone()
        d.pos = d.pos.detach()
        data_list.append(d)
    batch = Batch.from_data_list(data_list).to(device)
    energy, forces, sigma_comp = model.predict_with_force_uncertainty(
        batch, chunk_size=chunk_size
    )
    sigma_atom = model.per_atom_force_uncertainty(sigma_comp)
    if float(model.ll_cholesky.abs().sum()) > 0.0:
        sigma_E = model._compute_uncertainty(model._last_f,
                                             model._last_batch).detach()
    else:
        sigma_E = torch.full((batch.num_graphs,), float("nan"), device=device)

    idx = batch.batch.cpu().numpy()
    sa = sigma_atom.detach().cpu().numpy() * EV_TO_MEV
    fn = forces.norm(dim=-1).cpu().numpy()
    pos = batch.pos.detach().cpu().numpy()
    n_mol = int(idx.max()) + 1

    # Mean neighbours within the cutoff. This is the mechanism behind a zero
    # sigma_F: once a fragment drifts past the cutoff it has no edges, the
    # features stop depending on its coordinates and the Jacobian vanishes.
    neigh = np.empty(n_mol)
    for m in range(n_mol):
        p = pos[idx == m]
        dist = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        neigh[m] = (dist < cutoff).sum(axis=1).mean()

    out = {
        "sigma_F_mean": np.array([sa[idx == m].mean() for m in range(n_mol)]),
        "sigma_F_max": np.array([sa[idx == m].max() for m in range(n_mol)]),
        "force_rms": np.array([np.sqrt((fn[idx == m] ** 2).mean())
                               for m in range(n_mol)]),
        "force_max": np.array([fn[idx == m].max() for m in range(n_mol)]),
        "sigma_E": sigma_E.detach().cpu().numpy() * EV_TO_MEV,
        "energy": energy.detach().cpu().numpy().reshape(-1),
        "n_neighbours": neigh,
    }
    return out


def rollout(model, actor, molecules, args, device, measure_fn=None):
    """Drive the optimizer and record the uncertainty profile at every step.

    `measure_fn(model, states, device)` returns the per-molecule arrays listed in
    `keys`. It defaults to this module's LLPR `measure`; mve_traj_uncertainty.py
    passes its own so the rollout, explosion analysis and figure are shared
    rather than copied — only the uncertainty extraction differs between the two.
    """
    if measure_fn is None:
        measure_fn = partial(measure, chunk_size=args.jacobian_chunk_size)
    n = len(molecules)
    opt = LBFGSConformationOptimizer(
        n_parallel=n,
        optimizer=partial(LBFGS, lr=args.lr, max_iter=args.max_iter),
        grad_threshold=args.grad_threshold,
        lbfgs_device="cpu",
    )
    opt.reset(Batch.from_data_list(molecules))
    states = [o.state for o in opt.conformation_optimizers]
    start_pos = [s.pos.detach().clone() for s in states]

    keys = ["sigma_F_mean", "sigma_F_max", "force_rms", "force_max", "sigma_E",
            "energy", "n_neighbours"]
    traj = {k: [] for k in keys}
    traj["drift"] = []
    traj["step_disp_max"] = []
    prev_pos = [p.clone() for p in start_pos]
    done_at = np.full(n, -1)

    for step in range(args.n_steps + 1):
        m = measure_fn(model, states, device)
        for k in keys:
            traj[k].append(m[k])
        traj["drift"].append(np.array([
            float((s.pos.detach() - p).norm() / np.sqrt(s.pos.shape[0]))
            for s, p in zip(states, start_pos)
        ]))
        traj["step_disp_max"].append(np.array([
            float((s.pos.detach() - p).norm(dim=-1).max())
            for s, p in zip(states, prev_pos)
        ]))
        prev_pos = [s.pos.detach().clone() for s in states]
        if step == args.n_steps:
            break
        out = opt.act(actor)
        done = out["done"].cpu().numpy().reshape(-1)
        newly = (done_at < 0) & done
        done_at[newly] = step + 1
        if done.all():
            print(f"[traj] all {n} conformations converged at step {step + 1}")
            for pad in range(step + 1, args.n_steps + 1):
                for k in keys:
                    traj[k].append(traj[k][-1])
                traj["drift"].append(traj["drift"][-1])
                traj["step_disp_max"].append(np.zeros(n))
            break

    opt.loop.close()
    return {k: np.stack(v) for k, v in traj.items()}, done_at


def explosion_report(traj, jump_threshold):
    """For every conformation that blows apart, was it flagged beforehand?

    Exploded geometries are useless as training data — they are unphysical. The
    steps *leading up* to the blow-up are the interesting ones: something pushed
    an atom hard there. So for each event, report sigma_F on the step before it
    and how that ranks against the whole population at the same step.
    """
    disp = traj["step_disp_max"]
    sF = traj["sigma_F_mean"]
    sE = traj["sigma_E"]
    events = []
    for mol in range(disp.shape[1]):
        hits = np.where(disp[:, mol] > jump_threshold)[0]
        if hits.size == 0:
            continue
        t = int(hits[0])
        pre = max(t - 1, 0)
        events.append({
            "molecule": int(mol),
            "step": t,
            "jump_A": float(disp[t, mol]),
            "sigma_F_pre": float(sF[pre, mol]),
            "sigma_F_pre_percentile": float((sF[pre] < sF[pre, mol]).mean() * 100),
            "sigma_F_at_step0_percentile": float((sF[0] < sF[0, mol]).mean() * 100),
            "sigma_F_peak_before": float(sF[: t + 1, mol].max()),
            "sigma_E_pre_percentile": float((sE[pre] < sE[pre, mol]).mean() * 100),
            "force_max_pre": float(traj["force_max"][pre, mol]),
            "neighbours_first_over_last": float(
                traj["n_neighbours"][0, mol] / max(traj["n_neighbours"][-1, mol], 1e-9)
            ),
        })
    return events


def make_figure(steps, traj, out_path):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))

    s = traj["sigma_F_mean"]
    med = np.median(s, axis=1)
    q1 = np.percentile(s, 25, axis=1)
    q3 = np.percentile(s, 75, axis=1)
    ax.fill_between(steps, q1, q3, color=BLUE, alpha=0.20,
                    label="interquartile range")
    ax.plot(steps, med, "-", color=BLUE, lw=2.4, label=r"median $\sigma_F$")
    ax.set_xlabel("Optimisation step", fontsize=16)
    ax.set_ylabel(r"$\sigma_F$ per atom (meV/$\mathrm{\AA}$)", fontsize=16)
    ax.legend(fontsize=13)
    ax.grid(True, ls="-", lw=0.6, color="0.9")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=13)

    axb = ax2.twinx()
    ax2.plot(steps, np.median(traj["force_rms"], axis=1), "-", color="0.35",
             lw=2.2, label=r"median $|F|$ RMS (model)")
    axb.plot(steps, med / med[0], "-", color=BLUE, lw=2.4,
             label=r"$\sigma_F$ / $\sigma_F(0)$")
    axb.plot(steps, np.median(traj["sigma_E"], axis=1)
             / np.median(traj["sigma_E"], axis=1)[0], "--", color=RED, lw=2.2,
             label=r"$\sigma_E$ / $\sigma_E(0)$")
    ax2.set_xlabel("Optimisation step", fontsize=16)
    ax2.set_ylabel(r"$|F|$ RMS (eV/$\mathrm{\AA}$)", fontsize=16)
    axb.set_ylabel("relative uncertainty", fontsize=16)
    ax2.set_yscale("log")
    lines = ax2.get_lines() + axb.get_lines()
    ax2.legend(lines, [l.get_label() for l in lines], fontsize=12, loc="best")
    ax2.grid(True, ls="-", lw=0.6, color="0.9")
    ax2.set_axisbelow(True)
    ax2.tick_params(labelsize=13)
    axb.tick_params(labelsize=13)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True,
                   help="calibrated LLPR checkpoint (force branch must be fitted)")
    p.add_argument("--db", required=True, help="initial conformations lmdb")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--n-molecules", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-steps", type=int, default=100)
    p.add_argument("--jacobian-chunk-size", type=int, default=10)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--max-iter", type=int, default=5)
    p.add_argument("--grad-threshold", type=float, default=1e-5)
    p.add_argument("--forces-norm-limit", type=float, default=10.0)
    p.add_argument("--explosion-jump", type=float, default=1.0,
                   help="max single-atom displacement in one step (A) that "
                        "counts as a conformation blowing apart")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.checkpoint, device)
    if float(model.ll_force_cholesky.abs().sum()) == 0.0:
        raise SystemExit("[traj] checkpoint carries no force Cholesky — fit it "
                         "first with llpr_fit_eval.py --target forces")
    print(f"[traj] alpha_F={float(model.ll_force_multiplier):.4e} "
          f"alpha_E={float(model.ll_multiplier):.4e}")

    actor = ActorLLPR(model, forces_norm_limit=args.forces_norm_limit, device=0)

    env = _open_lmdb(args.db)
    with env.begin() as txn:
        n_db = _db_length(txn, env)
    env.close()
    rng = np.random.default_rng(args.seed)
    n_take = min(args.n_molecules, n_db)
    idx = np.sort(rng.choice(n_db, size=n_take, replace=False)) + 1
    molecules = read_lmdb(args.db, idx)
    print(f"[traj] {len(molecules)} conformations from {args.db} (db has {n_db})")

    chunks, dones = [], []
    for start in range(0, len(molecules), args.batch_size):
        chunk = molecules[start : start + args.batch_size]
        traj, done_at = rollout(model, actor, chunk, args, device)
        chunks.append(traj)
        dones.append(done_at)
        print(f"[traj] batch {start // args.batch_size}: {len(chunk)} confs, "
              f"converged {(done_at >= 0).sum()}/{len(chunk)}")

    traj = {k: np.concatenate([c[k] for c in chunks], axis=1) for k in chunks[0]}
    done_at = np.concatenate(dones)
    steps = np.arange(traj["sigma_F_mean"].shape[0])

    npz_path = os.path.join(args.output_dir, "llpr_traj_uncertainty.npz")
    np.savez_compressed(npz_path, steps=steps, done_at=done_at, **traj)
    png_path = os.path.join(args.output_dir, "llpr_traj_uncertainty.png")
    make_figure(steps, traj, png_path)

    med_F = np.median(traj["sigma_F_mean"], axis=1)
    med_E = np.median(traj["sigma_E"], axis=1)
    summary = {
        "n_conformations": int(traj["sigma_F_mean"].shape[1]),
        "n_steps": int(args.n_steps),
        "converged_fraction": float((done_at >= 0).mean()),
        "alpha_F": float(model.ll_force_multiplier),
        "alpha_E": float(model.ll_multiplier),
        "sigma_F_median_first": float(med_F[0]),
        "sigma_F_median_last": float(med_F[-1]),
        "sigma_F_growth": float(med_F[-1] / med_F[0]),
        "sigma_E_median_first": float(med_E[0]),
        "sigma_E_median_last": float(med_E[-1]),
        "sigma_E_growth": float(med_E[-1] / med_E[0]),
        "force_rms_median_first": float(np.median(traj["force_rms"], axis=1)[0]),
        "force_rms_median_last": float(np.median(traj["force_rms"], axis=1)[-1]),
        "drift_median_last": float(np.median(traj["drift"], axis=1)[-1]),
        # A conformation that flies apart has no edges inside the cutoff, so the
        # feature Jacobian — and with it sigma_F — collapses to exactly zero,
        # while sigma_E blows up. Count those: the force branch is blind to them.
        "n_sigma_F_zero_final": int((traj["sigma_F_mean"][-1] == 0).sum()),
        "n_drift_above_3A_final": int((traj["drift"][-1] > 3.0).sum()),
        "explosions": explosion_report(traj, args.explosion_jump),
        "profile": [
            {"step": int(s), "sigma_F_median": float(med_F[i]),
             "sigma_F_q25": float(np.percentile(traj["sigma_F_mean"][i], 25)),
             "sigma_F_q75": float(np.percentile(traj["sigma_F_mean"][i], 75)),
             "sigma_E_median": float(med_E[i]),
             "force_rms_median": float(np.median(traj["force_rms"][i])),
             "drift_median": float(np.median(traj["drift"][i]))}
            for i, s in enumerate(steps)
        ],
    }
    json_path = os.path.join(args.output_dir, "llpr_traj_uncertainty.json")
    with open(json_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "profile"},
                     indent=2))
    print(f"[traj] wrote {npz_path}\n[traj] wrote {png_path}\n[traj] wrote {json_path}")


if __name__ == "__main__":
    main()
