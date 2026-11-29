"""Rank-correlation between MVE sigma and true error, per head, per checkpoint.

Answers one question: does beta_nll damage sigma as an error-ranking signal?

The beta-NLL multiplier is detached, so per sample the stationary point in the
variance is still sigma^2 = residual^2 -- beta cannot move a root by scaling a
positive gradient. What beta DOES change is how samples are weighted against
each other, and sigma is a shared finite-capacity head, so the compromise it
settles on can shift. That is an argument, not a measurement. This is the
measurement.

Reports Spearman of each head against each error, including the cross terms,
because the dual-head model is only worth its extra head if sigma_E and sigma_F
rank *different* things -- if they are near-identical, "pick a head at
inference" is not a real choice.

Scope: this is a labelled static test set, which is the only place true error
exists, so it is the right instrument for "is the estimator intact". It is NOT
evidence of active-learning value -- LLPR's sigma_F scored 0.691 here and then
bought 0.15 pp in AL, because it barely varied along the model's own rollouts.
Trajectory variation is a separate check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.data import Batch
from torch_scatter import scatter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

sys.path.append(str(Path(__file__).resolve().parent))

from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402

from llpr_fit_eval import read_lmdb  # noqa: E402


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho via Pearson on average ranks (ties handled)."""
    def avg_rank(x):
        order = np.argsort(x, kind="stable")
        ranks = np.empty(len(x), dtype=np.float64)
        ranks[order] = np.arange(len(x), dtype=np.float64)
        # average the ranks of tied groups
        xs = x[order]
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            if j > i:
                ranks[order[i : j + 1]] = (i + j) / 2.0
            i = j + 1
        return ranks

    ra, rb = avg_rank(a), avg_rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def evaluate(model, data_list, batch_size, device):
    """Run the model over the data, returning per-molecule and per-atom arrays."""
    out = {k: [] for k in
           ("sigma_E", "sigma_F_mean", "sigma_F_max", "err_E", "err_F_mean",
            "sigma_F_atom", "err_F_atom")}

    for start in range(0, len(data_list), batch_size):
        chunk = data_list[start : start + batch_size]
        batch = Batch.from_data_list(chunk).to(device)

        # Not under no_grad: forces come from autograd through pos.
        energy, forces, energy_variance, force_variance = model(batch)

        n_mol = int(batch.batch.max().item()) + 1

        # Energy variance is summed over atoms, matching NLLLossMVE(target=energy):
        # the energy is a sum of per-atom contributions, so they add.
        sigma_E = scatter(energy_variance, batch.batch, dim=0,
                          dim_size=n_mol, reduce="sum").sqrt()

        err_E = (energy.squeeze() - batch.energy.squeeze()).abs()

        err_F_atom = torch.linalg.vector_norm(forces - batch.forces, dim=1)
        err_F_mean = scatter(err_F_atom, batch.batch, dim=0,
                             dim_size=n_mol, reduce="mean")

        sigma_F_atom = force_variance.sqrt()
        sigma_F_mean = scatter(sigma_F_atom, batch.batch, dim=0,
                               dim_size=n_mol, reduce="mean")
        # MVEOracle reduces its force branch with max, so report that too.
        sigma_F_max = scatter(sigma_F_atom, batch.batch, dim=0,
                              dim_size=n_mol, reduce="max")

        for k, v in (("sigma_E", sigma_E), ("sigma_F_mean", sigma_F_mean),
                     ("sigma_F_max", sigma_F_max), ("err_E", err_E),
                     ("err_F_mean", err_F_mean), ("sigma_F_atom", sigma_F_atom),
                     ("err_F_atom", err_F_atom)):
            out[k].append(v.detach().cpu().numpy())

    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", required=True,
                   metavar="LABEL=PATH",
                   help="Repeatable, e.g. --checkpoint beta0.0=/path/light_cp_epoch_30_nnp")
    p.add_argument("--model-config", required=True)
    p.add_argument("--db", required=True, help="Labelled LMDB (needs forces)")
    p.add_argument("--max-samples", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output", default=None, help="Optional path for a JSON summary")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = OmegaConf.load(args.model_config)

    print(f"[data] reading {args.db}", flush=True)
    data_list = read_lmdb(args.db)
    data_list = [d for d in data_list if hasattr(d, "forces")]
    if args.max_samples > 0:
        data_list = data_list[: args.max_samples]
    print(f"[data] {len(data_list)} labelled structures", flush=True)

    results = {}
    for spec in args.checkpoint:
        label, path = spec.split("=", 1)
        print(f"\n===== {label}  ({path})", flush=True)

        model = instantiate(cfg).to(device)
        # Probe whichever head this config actually builds: a force-only model
        # (dimenetplusplus_mve.yaml) has no energy_variance_nn, and a dual one
        # has both. Its sigma_E column is then meaningless, not wrong -- the
        # model emits zeros for the head it does not carry.
        probe = getattr(model, "energy_variance_nn", None) or model.force_variance_nn
        before = next(probe.parameters()).clone()
        load_checkpoint_with_remapping(model, path, map_location=device)
        after = next(probe.parameters())
        # load_checkpoint_with_remapping matches on the "nnp." prefix and stays
        # silent when nothing matches, which would leave a randomly initialised
        # model scoring garbage. Prove the weights actually moved.
        assert not torch.equal(before, after), (
            f"checkpoint {path} changed no weights -- key prefixes did not match"
        )
        model.eval()

        r = evaluate(model, data_list, args.batch_size, device)

        rho = {
            "sigma_E_vs_err_E": spearman(r["sigma_E"], r["err_E"]),
            "sigma_F_mean_vs_err_F": spearman(r["sigma_F_mean"], r["err_F_mean"]),
            "sigma_F_max_vs_err_F": spearman(r["sigma_F_max"], r["err_F_mean"]),
            "sigma_F_atom_vs_err_F_atom": spearman(r["sigma_F_atom"], r["err_F_atom"]),
            # cross terms: is either head just a proxy for the other?
            "sigma_E_vs_err_F": spearman(r["sigma_E"], r["err_F_mean"]),
            "sigma_F_mean_vs_err_E": spearman(r["sigma_F_mean"], r["err_E"]),
            "sigma_E_vs_sigma_F": spearman(r["sigma_E"], r["sigma_F_mean"]),
        }
        scale = {
            "mean_err_E": float(r["err_E"].mean()),
            "mean_sigma_E": float(r["sigma_E"].mean()),
            "mean_err_F": float(r["err_F_mean"].mean()),
            "mean_sigma_F": float(r["sigma_F_mean"].mean()),
        }
        # >1 means overconfident: sigma smaller than the error it should predict.
        scale["overconfidence_E"] = scale["mean_err_E"] / max(scale["mean_sigma_E"], 1e-30)
        scale["overconfidence_F"] = scale["mean_err_F"] / max(scale["mean_sigma_F"], 1e-30)

        results[label] = {"spearman": rho, "scale": scale}
        for k, v in rho.items():
            print(f"  rho {k:32s} {v: .4f}", flush=True)
        for k, v in scale.items():
            print(f"  {k:32s} {v:.6g}", flush=True)

        del model
        torch.cuda.empty_cache()

    print("\n===== SUMMARY (Spearman sigma vs true error) =====")
    print(f"{'checkpoint':12s} {'sigma_E/err_E':>14s} {'sigma_F/err_F':>14s} "
          f"{'sigF_atom':>10s} {'overconf_E':>11s} {'overconf_F':>11s}")
    for label, v in results.items():
        s, sc = v["spearman"], v["scale"]
        print(f"{label:12s} {s['sigma_E_vs_err_E']:14.4f} "
              f"{s['sigma_F_mean_vs_err_F']:14.4f} "
              f"{s['sigma_F_atom_vs_err_F_atom']:10.4f} "
              f"{sc['overconfidence_E']:11.2f} {sc['overconfidence_F']:11.2f}")

    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))
        print(f"\n[saved] {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
