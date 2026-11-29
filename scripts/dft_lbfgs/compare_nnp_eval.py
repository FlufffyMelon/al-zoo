"""Compare NNP eval results with the DFT-LBFGS re-relaxation of the test set.

Every NNP eval (results/*_eval5k/conf_*/results.lmdb) stores, per test
conformation, the final geometry of the 200-step NNP L-BFGS run and its DFT
energy. Its success metric needs an "optimal" DFT energy per conformation. This
script recomputes the eval metrics against several references:

  A     optimal_energy of test_trajectories_initial (converged, other optimizer)
  B100  DFT-LBFGS energy after 100 iterations (same optimizer as the NNP, but
        on the DFT surface and 10x fewer iterations than the NNP's ~1000)
  Bmin  lowest energy along the DFT-LBFGS trajectory
  best  min(A, Bmin): lowest DFT energy known for the conformation

and checks whether the minima agree geometrically (heavy-atom Kabsch RMSD).
All energies follow the lmdb convention (DFT total minus atomrefs), Hartree.

  python scripts/dft_lbfgs/compare_nnp_eval.py \
      --dft-lbfgs results/dft_lbfgs/test_lbfgs --override 1145=results/dft_lbfgs/test_lbfgs_fix1145 \
      --out results/dft_lbfgs/nnp_comparison
"""

import argparse
import glob
import json
import os
import zlib

import lmdb
import numpy as np
import orjson

HARTREE2KCAL = 627.509474
KCAL2HARTREE = 0.0015936  # GOLF/utils/evaluation_utils.py: the success threshold
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def scalar(v):
    if v is None:
        return None
    if isinstance(v, list):
        return None if not v or v[0] is None else float(v[0])
    return float(v)


def open_ro(path):
    return lmdb.open(path, subdir=False, readonly=True, lock=False, readahead=False, meminit=False)


def kabsch_rmsd(p, q):
    p = p - p.mean(0)
    q = q - q.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((p @ r - q) ** 2).sum(1).mean()))


def load_initial(db_path):
    out = {}
    with open_ro(db_path).begin() as txn:
        blob = txn.get(b"atomrefs")
        try:
            atomrefs = orjson.loads(zlib.decompress(blob))
        except zlib.error:
            atomrefs = orjson.loads(blob)
        atomrefs = np.asarray(atomrefs["energy"] if isinstance(atomrefs, dict) else atomrefs)
        for k, v in txn.cursor():
            if k.isdigit():
                d = orjson.loads(zlib.decompress(v))
                out[int(k)] = {
                    "z": np.asarray(d["numbers"]),
                    "e_init": scalar(d["data"]["energy"]),
                    "e_A": scalar(d["data"]["optimal_energy"]),
                    "g_A": np.asarray(d["data"]["optimal_geometry"]),
                    "smiles": d["smiles"],
                }
    return out, atomrefs


def load_dft_lbfgs(run_dir, atomrefs, keys=None):
    out = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "traj", "conf_*.jsonl"))):
        key = int(os.path.basename(path)[5:10])
        if keys is not None and key not in keys:
            continue
        evals, status = [], "active"
        with open(path) as f:
            for line in f:
                e = json.loads(line)
                if e["event"] == "init":
                    shift = float(atomrefs[e["numbers"]].sum())
                elif e["event"] == "eval":
                    evals.append(e)
                elif e["event"] == "done":
                    status = e["status"]
                elif e["event"] == "reopen":
                    status = "active"
        energies = np.array([e["energy"] for e in evals]) - shift
        out[key] = {
            "status": status,
            "n_iter": evals[-1]["iter"],
            "e_B0": energies[0],
            "e_B100": energies[-1],
            "e_Bmin": energies.min(),
            "energies": energies,
            "g_B": np.asarray(evals[-1]["positions"]),
            "fmax_B": evals[-1]["fmax"],
            "src": run_dir,
        }
    return out


def load_eval(path):
    out = {}
    with open_ro(path).begin() as txn:
        for k, v in txn.cursor():
            if not k.isdigit():
                continue
            d = orjson.loads(zlib.decompress(v))
            out[int(k)] = {
                "e_final": scalar(d["data"].get("final_energy")),
                "e_init": scalar(d["data"].get("initial_energy")),
                "e_opt": scalar(d["data"].get("optimal_energy")),
                "g": np.asarray(d["positions"]),
            }
    return out


def metrics(e_init, e_final, e_ref):
    """Eval metrics (GOLF/utils/evaluation_utils.py), over conformations with a DFT answer."""
    delta = (e_final - e_ref) * HARTREE2KCAL
    pct = (e_init - e_final) / (e_init - e_ref) * 100
    return {
        "success_pct": float(np.mean(delta < KCAL2HARTREE * HARTREE2KCAL) * 100),
        "avg_pct_optimized": float(np.mean(pct)),
        "median_pct_optimized": float(np.median(pct)),
        "mean_delta_kcal": float(np.mean(delta)),
        "median_delta_kcal": float(np.median(delta)),
        "below_ref_pct": float(np.mean(delta < -0.1) * 100),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=os.path.join(REPO_ROOT, "data", "test_trajectories_initial.lmdb"))
    p.add_argument("--dft-lbfgs", required=True)
    p.add_argument("--override", action="append", default=[],
                   help="KEY=RUN_DIR: take conformation KEY from another DFT-LBFGS run")
    p.add_argument("--evals", default=os.path.join(REPO_ROOT, "results", "*_eval5k", "conf_*", "results.lmdb"))
    p.add_argument("--rmsd-evals", default="llpr_eval5k/conf_0,mve_eval5k/conf_5000",
                   help="evals for the per-conformation geometry (basin) analysis")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    init, atomrefs = load_initial(args.db)
    dft = load_dft_lbfgs(args.dft_lbfgs, atomrefs)
    for spec in args.override:
        key, run = spec.split("=")
        dft.update(load_dft_lbfgs(run, atomrefs, keys={int(key)}))
    keys = sorted(k for k in init if k in dft)
    print(f"{len(keys)} conformations with DFT-LBFGS data; statuses "
          f"{ {s: sum(dft[k]['status'] == s for k in keys) for s in {dft[k]['status'] for k in keys}} }")

    e_init = np.array([init[k]["e_init"] for k in keys])
    e_B0 = np.array([dft[k]["e_B0"] for k in keys])
    refs = {
        "A": np.array([init[k]["e_A"] for k in keys]),
        "B100": np.array([dft[k]["e_B100"] for k in keys]),
        "Bmin": np.array([dft[k]["e_Bmin"] for k in keys]),
    }
    refs["best"] = np.minimum(refs["A"], refs["Bmin"])

    # ── References against each other ────────────────────────────────────
    ref_report = {}
    d_start = (e_B0 - e_init) * HARTREE2KCAL
    ref_report["start_dft_minus_lmdb_kcal"] = {
        "max_abs": float(np.abs(d_start).max()),
        "n_above_0.01": int((np.abs(d_start) > 0.01).sum()),
        "keys_above_0.01": [k for k, d in zip(keys, d_start) if abs(d) > 0.01],
    }
    gap = (refs["B100"] - refs["A"]) * HARTREE2KCAL
    heavy = {k: init[k]["z"] > 1 for k in keys}
    rmsd_AB = np.array([kabsch_rmsd(init[k]["g_A"][heavy[k]], dft[k]["g_B"][heavy[k]]) for k in keys])
    last20 = np.array([(dft[k]["energies"][-21] - dft[k]["energies"][-1]) * HARTREE2KCAL
                       if len(dft[k]["energies"]) > 21 else np.nan for k in keys])
    ref_report["B100_minus_A_kcal"] = {
        "median": float(np.median(gap)), "p10": float(np.percentile(gap, 10)),
        "p90": float(np.percentile(gap, 90)),
        "lt_0": float(np.mean(gap < 0) * 100), "lt_0.1": float(np.mean(gap < 0.1) * 100),
        "lt_1": float(np.mean(gap < 1) * 100), "gt_3": float(np.mean(gap > 3) * 100),
    }
    ref_report["rmsd_A_vs_B100_heavy_A"] = {
        "median": float(np.median(rmsd_AB)), "p90": float(np.percentile(rmsd_AB, 90)),
        "lt_0.1": float(np.mean(rmsd_AB < 0.1) * 100), "lt_0.25": float(np.mean(rmsd_AB < 0.25) * 100),
        "gt_0.5": float(np.mean(rmsd_AB > 0.5) * 100), "gt_1.0": float(np.mean(rmsd_AB > 1.0) * 100),
    }
    # Same basin, B just not converged: geometry close, B above A.
    # Different basin: geometry far apart.
    same = rmsd_AB < 0.25
    ref_report["basin_classes_pct"] = {
        "same_geometry(<0.25A)": float(np.mean(same) * 100),
        "same_geometry_B_within_1kcal": float(np.mean(same & (gap < 1)) * 100),
        "different_geometry(>=0.25A)_A_lower_by_>1kcal": float(np.mean(~same & (gap > 1)) * 100),
        "different_geometry_B_lower": float(np.mean(~same & (gap < 0)) * 100),
    }
    ref_report["dft_lbfgs_drop_last20_iters_kcal"] = {
        "median": float(np.nanmedian(last20)), "p90": float(np.nanpercentile(last20, 90))}
    ref_report["best_from"] = {"A": float(np.mean(refs["A"] <= refs["Bmin"]) * 100),
                               "Bmin": float(np.mean(refs["Bmin"] < refs["A"]) * 100)}

    # ── NNP evals against each reference ────────────────────────────────
    rows = []
    seen = set()
    for path in sorted(glob.glob(args.evals)):
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        label = os.path.relpath(os.path.dirname(path), os.path.join(REPO_ROOT, "results"))
        ev = load_eval(path)
        idx = [i for i, k in enumerate(keys) if k in ev and ev[k]["e_final"] is not None]
        if not idx:
            continue
        ks = [keys[i] for i in idx]
        e_fin = np.array([ev[k]["e_final"] for k in ks])
        # Sanity: the eval's stored initial/optimal energies are the lmdb ones.
        e_init_ev = np.array([ev[k]["e_init"] for k in ks])
        assert np.allclose(e_init_ev, e_init[idx]), label
        row = {"eval": label, "n_valid": len(idx),
               "n_dft_failed": sum(1 for k in keys if k in ev and ev[k]["e_final"] is None)}
        for name, e_ref in refs.items():
            for m, v in metrics(e_init[idx], e_fin, e_ref[idx]).items():
                row[f"{name}:{m}"] = v
        rows.append(row)

    # Rank agreement between references across all evals.
    def ranks(x):
        return np.argsort(np.argsort(x))

    succ = {name: np.array([r[f"{name}:success_pct"] for r in rows]) for name in refs}
    rank_corr = {}
    for name in ("B100", "Bmin", "best"):
        rank_corr[f"spearman_success_A_vs_{name}"] = float(np.corrcoef(ranks(succ["A"]), ranks(succ[name]))[0, 1])

    # ── Basin analysis for selected evals ───────────────────────────────
    basin = {}
    for label in [s for s in args.rmsd_evals.split(",") if s]:
        path = os.path.join(REPO_ROOT, "results", label, "results.lmdb")
        if not os.path.exists(path):
            continue
        ev = load_eval(path)
        r_A, r_B, dA, dB, dbest = [], [], [], [], []
        for i, k in enumerate(keys):
            if k not in ev or ev[k]["e_final"] is None:
                continue
            g = ev[k]["g"]
            h = heavy[k]
            r_A.append(kabsch_rmsd(g[h], init[k]["g_A"][h]))
            r_B.append(kabsch_rmsd(g[h], dft[k]["g_B"][h]))
            dA.append((ev[k]["e_final"] - refs["A"][i]) * HARTREE2KCAL)
            dB.append((ev[k]["e_final"] - refs["B100"][i]) * HARTREE2KCAL)
            dbest.append((ev[k]["e_final"] - refs["best"][i]) * HARTREE2KCAL)
        r_A, r_B, dA, dB, dbest = map(np.array, (r_A, r_B, dA, dB, dbest))
        fail_A = dA >= 1
        basin[label] = {
            "n": int(len(r_A)),
            "rmsd_to_A_median": float(np.median(r_A)), "rmsd_to_B100_median": float(np.median(r_B)),
            "closer_to_B100_pct": float(np.mean(r_B < r_A) * 100),
            "near_A(<0.25)_pct": float(np.mean(r_A < 0.25) * 100),
            "near_B100(<0.25)_pct": float(np.mean(r_B < 0.25) * 100),
            "failures_under_A": int(fail_A.sum()),
            "failures_under_A_that_are_near_B100(<0.25)": int((fail_A & (r_B < 0.25)).sum()),
            "failures_under_A_far_from_both(>=0.5)": int((fail_A & (r_A >= 0.5) & (r_B >= 0.5)).sum()),
            "failures_under_A_success_under_B100": int((fail_A & (dB < 1)).sum()),
            "successes_under_A_fail_under_B100": int((~fail_A & (dB >= 1)).sum()),
        }

    report = {"references": ref_report, "rank_correlation": rank_corr, "basin": basin}
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    import csv
    with open(os.path.join(args.out, "eval_metrics_by_reference.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    per_conf = os.path.join(args.out, "references_per_conformation.csv")
    with open(per_conf, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lmdb_key", "smiles", "dft_lbfgs_status", "e_init", "e_dft_start", "e_A", "e_B100", "e_Bmin",
                    "B100_minus_A_kcal", "rmsd_A_B100_heavy", "fmax_B100", "dft_lbfgs_source"])
        for i, k in enumerate(keys):
            w.writerow([k, init[k]["smiles"], dft[k]["status"], e_init[i], e_B0[i], refs["A"][i], refs["B100"][i],
                        refs["Bmin"][i], gap[i], rmsd_AB[i], dft[k]["fmax_B"], dft[k]["src"]])
    print(json.dumps(report, indent=1))
    print(f"wrote {args.out}/report.json, eval_metrics_by_reference.csv, references_per_conformation.csv")


if __name__ == "__main__":
    main()
