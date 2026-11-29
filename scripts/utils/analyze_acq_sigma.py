"""Does the acquisition signal sigma rank the true error, does it rank molecules or
steps, what would the acquisition rule pick, and does sigma flag failed
optimisations? Reads the dumps of acq_sigma_dump.py (numpy / pandas only, no torch).

Extends analyze_delta_sigma.py (MVE only) to every method. Parts:

A  sigma vs true error along the DFT reference trajectories of the 2000 eval molecules
   (pooled / step-0 / within-trajectory Spearman, between- vs within-trajectory variance
   of log sigma and log error, ICC(1), sigma vs DFT force norm and step index).
B  Simulated acquisition on those trajectories. Threshold = 0.95 quantile of the
   per-trajectory MAXIMUM of sigma over steps 1..TL-1, which is what
   GOLF.uncertainty.calibration.calibrate_threshold computes (running max per episode,
   env_steps >= 2, i.e. the start geometry excluded; training TL = 50 steps).
     sigma_thr_all        every conformation with sigma > thr
     sigma_first_cross    the actor's rule: the first step t in 1..TL-1 with sigma > thr,
                          one pick per trajectory; a trajectory whose START geometry is
                          above thr is cut at step 1 without a DFT call (no pick)
     sigma_top5           top 5 % of all conformations by sigma (pooled quantile)
   Controls: random with the same relative-step histogram (20 bins of step/n_steps_traj),
   uniform random (same n), oracle top 5 % by true error. 100 draws per random control.
C  sigma at the final / start geometry of each eval optimisation vs its outcome (AUROC)
   and vs the true error at the final geometry.

Usage: analyze_acq_sigma.py --dump DIR --tasks tasks.json --archive DIR --out DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HA2KCAL = 627.509474
TL = 50                 # training env timelimit -> steps 0..49
Q = 0.95                # calibration target_quantile
N_DRAWS = 100
MIN_STEPS_WITHIN = 5    # trajectories used for within-trajectory Spearman
M_EQUAL = 9             # steps per trajectory in the equal-weight decomposition (min length is 9)
N_SUB = 20              # subsamples averaged for the equal-weight decomposition
REL_BINS = np.linspace(0, 1, 21)
ERRORS = ["err_F_max_kcalmolA", "err_F_mean_kcalmolA", "err_E_kcalmol"]


# --------------------------------------------------------------------------- stats
def rankavg(x):
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    first = np.r_[True, xs[1:] != xs[:-1]]
    grp = np.cumsum(first) - 1
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], len(xs)]
    avg = (starts + ends - 1) / 2.0
    r = np.empty(len(x))
    r[order] = avg[grp]
    return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra, rb = rankavg(a[ok]), rankavg(b[ok])
    ra -= ra.mean()
    rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else np.nan


def auroc(score, label):
    """P(score_pos > score_neg), ties count 1/2 (Mann-Whitney)."""
    ok = np.isfinite(score)
    s, y = score[ok], label[ok].astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankavg(s) + 1  # 1-based average ranks
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def decomposition(x, groups):
    """Between/within split of x over groups: eta^2 (SS share) and ICC(1) (one-way ANOVA)."""
    ok = np.isfinite(x)
    x, g = x[ok], groups[ok]
    codes, inv, n = np.unique(g, return_inverse=True, return_counts=True)
    k, N = len(codes), len(x)
    means = np.bincount(inv, x) / n
    grand = x.mean()
    ssb = float((n * (means - grand) ** 2).sum())
    ssw = float(((x - means[inv]) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    return ssb / (ssb + ssw), float(icc)


def decomposition_equal(x, groups, rng):
    """Same with every trajectory contributing M_EQUAL random steps (averaged over N_SUB draws)."""
    idx_by = pd.Series(np.arange(len(x))).groupby(groups).apply(np.array)
    eta, icc = [], []
    for _ in range(N_SUB):
        sel = np.concatenate([rng.choice(ix, M_EQUAL, replace=False) for ix in idx_by if len(ix) >= M_EQUAL])
        e, i = decomposition(x[sel], groups[sel])
        eta.append(e)
        icc.append(i)
    return float(np.mean(eta)), float(np.mean(icc))


# --------------------------------------------------------------------------- loading
def sigma_columns(method, z):
    """kcal/mol units. acq_signal is the oracle's quantity verbatim (variance for force methods)."""
    c = {}
    if method == "llpr":
        c["acq_signal_sigmaE_kcalmol"] = z["E_sigma"] * HA2KCAL
        c["sigma_E_kcalmol"] = z["E_sigma"] * HA2KCAL
        c["sigma_E_per_atom_kcalmol"] = z["E_sigma"] * HA2KCAL / z["n_atoms_"]
        primary = "sigma_E_kcalmol"
    else:
        c["acq_signal_varFmax_kcal2mol2A2"] = z["F_var_max"] * HA2KCAL ** 2
        c["sigma_F_max_kcalmolA"] = np.sqrt(np.clip(z["F_var_max"], 0, None)) * HA2KCAL
        c["sigma_F_mean_kcalmolA"] = z["F_sigma_mean"] * HA2KCAL
        c["sigma_F_rms_kcalmolA"] = np.sqrt(np.clip(z["F_var_mean"], 0, None)) * HA2KCAL
        if method == "de":
            c["sigma_F_aleatoric_max_kcalmolA"] = np.sqrt(np.clip(z["F_alea_var_max"], 0, None)) * HA2KCAL
        if method == "ens_heads":
            c["sigma_E_heads_kcalmol"] = np.sqrt(np.clip(z["E_var_heads"], 0, None)) * HA2KCAL
        primary = "sigma_F_max_kcalmolA"
    return c, primary


def load_traj(dump, task, test_set):
    z = dict(np.load(dump / f"{task['label']}__dft_traj.npz"))
    z["n_atoms_"] = z["n_atoms"].astype(float)
    sig, primary = sigma_columns(task["method"], z)
    df = pd.DataFrame({"lmdb_idx": z["lmdb_idx"], "moses_id": z["moses_id"],
                       "nabla_conformation_id": z["conformation_id"], "step": z["iteration"],
                       "n_atoms": z["n_atoms"], "model_ok": z["model_ok"], **sig,
                       "err_E_kcalmol": z["err_E"] * HA2KCAL,
                       "signed_err_E_kcalmol": (z["e_pred"] - z["e_true"]) * HA2KCAL,
                       "err_F_mean_kcalmolA": z["err_F_mean"] * HA2KCAL,
                       "err_F_max_kcalmolA": z["err_F_max"] * HA2KCAL,
                       "err_F_rmse_comp_kcalmolA": z["err_F_rmse_comp"] * HA2KCAL,
                       "f_dft_fro_kcalmolA": z["f_dft_fro"] * HA2KCAL,
                       "f_dft_max_atom_kcalmolA": z["f_dft_max_atom"] * HA2KCAL})
    df = df.merge(test_set, on=["moses_id", "nabla_conformation_id"], how="left")
    n_unmapped = int(df.conformation_id.isna().sum())
    n_traj_unmapped = df[df.conformation_id.isna()].groupby(["moses_id", "nabla_conformation_id"]).ngroups
    df = df[df.conformation_id.notna()].copy()
    df["conformation_id"] = df.conformation_id.astype(int)
    df["n_steps_traj"] = df.groupby("conformation_id").step.transform("size")
    df["rel_step"] = df.step / df.n_steps_traj
    return df, primary, {"n_rows_unmapped_dropped": n_unmapped, "n_traj_unmapped_dropped": int(n_traj_unmapped)}


# --------------------------------------------------------------------------- part A
def part_a(df, sigma_cols, primary, matched, rng):
    g = df.conformation_id.values
    trajs = [ix for ix in pd.Series(np.arange(len(df))).groupby(g).apply(np.array) if len(ix) >= MIN_STEPS_WITHIN]
    step = df.step.values.astype(float)
    fnorm = df.f_dft_fro_kcalmolA.values
    s0 = df.step.values == 0
    rows = []
    for sc in sigma_cols:
        s = df[sc].values
        ls = np.log(np.clip(s.astype(float), 1e-300, None))
        eta_s, icc_s = decomposition(ls, g)
        eta_s_eq, icc_s_eq = decomposition_equal(ls, g, rng)
        rho_f = [spearman(s[t], fnorm[t]) for t in trajs]
        rho_step = [spearman(s[t], step[t]) for t in trajs]
        for ec in ERRORS:
            e = df[ec].values
            le = np.log(np.clip(e.astype(float), 1e-300, None))
            eta_e, icc_e = decomposition(le, g)
            eta_e_eq, icc_e_eq = decomposition_equal(le, g, rng)
            rho_in = np.array([spearman(s[t], e[t]) for t in trajs])
            extra = {}
            if ec == "err_E_kcalmol":
                # log|dE| is dominated by zero crossings of the signed error along a
                # trajectory; the signed error itself shows whether the energy error
                # is a per-molecule offset.
                se = df.signed_err_E_kcalmol.values
                extra["signed_errE_between_share_allsteps"], extra["signed_errE_icc1_allsteps"] = decomposition(se, g)
                (extra["signed_errE_between_share_equalweight"],
                 extra["signed_errE_icc1_equalweight"]) = decomposition_equal(se, g, rng)
            rows.append({
                "sigma": sc, "error": ec, "is_acq_signal_rank": sc == primary,
                "is_matched_pair": sc == primary and ec == matched,
                "n_conformations": len(df), "n_trajectories": int(len(np.unique(g))),
                "spearman_pooled": spearman(s, e), "spearman_step0": spearman(s[s0], e[s0]),
                "within_traj_spearman_median": float(np.nanmedian(rho_in)),
                "within_traj_spearman_p25": float(np.nanpercentile(rho_in, 25)),
                "within_traj_spearman_p75": float(np.nanpercentile(rho_in, 75)),
                "within_traj_share_positive": float(np.nanmean(rho_in > 0)),
                "n_traj_within": len(trajs),
                "logsigma_between_share_allsteps": eta_s, "logsigma_icc1_allsteps": icc_s,
                "logsigma_between_share_equalweight": eta_s_eq, "logsigma_icc1_equalweight": icc_s_eq,
                "logerr_between_share_allsteps": eta_e, "logerr_icc1_allsteps": icc_e,
                "logerr_between_share_equalweight": eta_e_eq, "logerr_icc1_equalweight": icc_e_eq,
                "spearman_sigma_vs_dft_fnorm_pooled": spearman(s, fnorm),
                "spearman_sigma_vs_dft_fnorm_within_median": float(np.nanmedian(rho_f)),
                "spearman_sigma_vs_step_within_median": float(np.nanmedian(rho_step)),
                "spearman_err_vs_dft_fnorm_pooled": spearman(e, fnorm),
                "spearman_err_vs_dft_fnorm_within_median": float(np.nanmedian(
                    [spearman(e[t], fnorm[t]) for t in trajs])),
                **extra,
            })
    return rows


# --------------------------------------------------------------------------- part B
class Pool:
    """Per-checkpoint arrays the selection metrics need."""

    def __init__(self, df, sc):
        self.df = df
        self.s = df[sc].values
        self.g = df.conformation_id.values
        self.step = df.step.values
        self.rel = df.rel_step.values
        self.has_S = df.contains_S.values.astype(bool)
        mol_mean = df.groupby("conformation_id")[sc].mean()
        top = mol_mean.index[mol_mean.rank(ascending=False, method="first") <= 0.1 * len(mol_mean)]
        self.top_sigma_mol = np.isin(self.g, top.values)
        self.err = {ec: df[ec].values for ec in ERRORS}
        self.top10 = {ec: v > np.quantile(v, 0.9) for ec, v in self.err.items()}
        self.top5 = {ec: v > np.quantile(v, 0.95) for ec, v in self.err.items()}
        self.top1 = {ec: v > np.quantile(v, 0.99) for ec, v in self.err.items()}
        # the replay buffer drops states with ||F_DFT||_Frobenius >= 1 Ha/A
        self.buffer_dropped = df.f_dft_fro_kcalmolA.values >= HA2KCAL
        # within-trajectory error percentile of every conformation: share of the
        # trajectory's conformations with a smaller error, in %
        self.within_pct = {}
        for ec, v in self.err.items():
            pct = np.empty(len(v))
            for _, ix in pd.Series(np.arange(len(v))).groupby(self.g):
                ix = ix.values
                vv = v[ix]
                pct[ix] = (np.searchsorted(np.sort(vv), vv, side="left") / len(vv)) * 100
            self.within_pct[ec] = pct
        self.bin = np.clip(np.digitize(self.rel, REL_BINS) - 1, 0, len(REL_BINS) - 2)
        self.by_bin = [np.flatnonzero(self.bin == b) for b in range(len(REL_BINS) - 1)]

    def metrics(self, pick, ec):
        e = self.err[ec][pick]
        g = self.g[pick]
        _, cnt = np.unique(g, return_counts=True)
        return {"n_picks": len(pick), "n_molecules": len(cnt), "max_picks_per_molecule": int(cnt.max()),
                "share_picks_top10pct_sigma_molecules": float(self.top_sigma_mol[pick].mean()),
                "mean_err": float(e.mean()), "median_err": float(np.median(e)),
                "share_picks_in_top10pct_err": float(self.top10[ec][pick].mean()),
                "share_picks_in_top1pct_err": float(self.top1[ec][pick].mean()),
                "median_within_traj_err_pct": float(np.median(self.within_pct[ec][pick])),
                "recall_top5pct_err": float(self.top5[ec][pick].sum() / self.top5[ec].sum()),
                "median_rel_step": float(np.median(self.rel[pick])),
                "share_picks_with_S": float(self.has_S[pick].mean()),
                "share_picks_dropped_by_buffer_force_filter": float(self.buffer_dropped[pick].mean())}

    def random_same_step(self, pick, rng):
        hist = np.bincount(self.bin[pick], minlength=len(REL_BINS) - 1)
        out = []
        for b, c in enumerate(hist):
            if c:
                pool = self.by_bin[b]
                out.append(rng.choice(pool, c, replace=c > len(pool)))
        return np.concatenate(out)


def sigma_selectors(P):
    s, step, g = P.s, P.step, P.g
    win = (step >= 1) & (step <= TL - 1)
    traj_max = pd.Series(np.where(win, s, -np.inf)).groupby(g).max()
    thr = float(np.quantile(traj_max.values, Q))
    sel = {"sigma_thr_all": np.flatnonzero(s > thr)}
    first, killed = [], 0
    for _, ix in pd.Series(np.arange(len(s))).groupby(g):
        ix = ix.values[np.argsort(step[ix.values])]
        if s[ix[0]] > thr:          # flagged at env step 1 -> episode ends, no DFT
            killed += 1
            continue
        hit = ix[win[ix] & (s[ix] > thr)]
        if len(hit):
            first.append(hit[0])
    sel["sigma_first_cross"] = np.array(first, dtype=int)
    sel["sigma_top5"] = np.flatnonzero(s > np.quantile(s, 0.95))
    info = {"threshold": thr, "threshold_rule": "q0.95 over trajectories of max sigma over steps 1..49",
            "n_traj_killed_at_step1": killed,
            "n_traj_with_step0_above_thr": int((pd.Series(s[step == 0]) > thr).sum())}
    return sel, info


def part_b(df, sc, rng):
    P = Pool(df, sc)
    sel, info = sigma_selectors(P)
    rows = []

    def emit(name, matched_to, picks_list):
        for ec in ERRORS:
            ms = [P.metrics(p, ec) for p in picks_list]
            row = {"selector": name, "matched_to": matched_to, "error": ec, "n_draws": len(ms)}
            for k in ms[0]:
                v = np.array([m[k] for m in ms], dtype=float)
                row[k] = float(v.mean())
                if len(ms) > 1:
                    row[f"{k}_p5"] = float(np.percentile(v, 5))
                    row[f"{k}_p95"] = float(np.percentile(v, 95))
            rows.append(row)

    for name, pick in sel.items():
        emit(name, "", [pick])
        emit("random_same_step", name, [P.random_same_step(pick, rng) for _ in range(N_DRAWS)])
        emit("uniform_random", name, [rng.choice(len(P.s), len(pick), replace=False) for _ in range(N_DRAWS)])
    for ec in ERRORS:
        pick = np.flatnonzero(P.top5[ec])
        ms = P.metrics(pick, ec)
        rows.append({"selector": "oracle_top5_err", "matched_to": "", "error": ec, "n_draws": 1, **ms})
    for r in rows:
        r.update(sigma=sc, **info)
    return rows


# --------------------------------------------------------------------------- part C
def load_final(dump, task, outcomes, evalpc):
    z = dict(np.load(dump / f"{task['label']}__final_geom.npz"))
    df = pd.DataFrame({"conformation_id": z["conformation_id"], "has_final_geometry": z["has_final_geometry"]})
    for where in ("final", "start"):
        zz = {k.split("__", 1)[1]: v for k, v in z.items() if k.startswith(f"{where}__")}
        zz["n_atoms_"] = np.full(len(df), np.nan)
        sig, primary = sigma_columns(task["method"], zz)
        for k, v in sig.items():
            if "per_atom" not in k:
                df[f"{where}_{k}"] = v
        df[f"{where}_model_ok"] = zz["model_ok"]
        df[f"{where}_model_f_max_atom_kcalmolA"] = zz["f_pred_max_atom"] * HA2KCAL
    key = (outcomes.run_key == task["run_key"]) & (outcomes.n_confs == task["n_confs"])
    o = outcomes[key][["conformation_id", "category", "success", "dft_failed", "e_res_kcalmol", "done_step",
                       "n_bonds_broken", "rmsd_to_dft_opt_A"]]
    key = (evalpc.run_key == task["run_key"]) & (evalpc.n_confs == task["n_confs"])
    ev = evalpc[key][["conformation_id", "final_energy_mse", "final_force_mse"]].copy()
    ev["final_abs_err_E_kcalmol"] = np.sqrt(ev.final_energy_mse) * HA2KCAL
    ev["final_rmse_F_comp_kcalmolA"] = np.sqrt(ev.final_force_mse) * HA2KCAL
    df = df.merge(o, on="conformation_id", how="left").merge(ev, on="conformation_id", how="left")
    df["exploded"] = df.category == "dft_failed_exploded"
    df.insert(0, "n_confs", task["n_confs"])
    df.insert(0, "run_key", task["run_key"])
    df.insert(0, "checkpoint", task["label"])
    return df, primary


def part_c(df, primary):
    cat = df.category
    succ = cat == "success"
    fail = cat.isin(["near_miss_1to3", "miss_gt3", "dft_failed_exploded"])
    row = {"n_success": int(succ.sum()), "n_near_miss": int((cat == "near_miss_1to3").sum()),
           "n_miss_gt3": int((cat == "miss_gt3").sum()), "n_exploded": int(df.exploded.sum()),
           "n_dft_failed_intact_excluded": int((cat == "dft_failed_intact").sum()),
           "n_final_sigma_nonfinite": int((~np.isfinite(df[f"final_{primary}"])).sum()),
           "n_exploded_final_sigma_nonfinite": int((df.exploded & ~np.isfinite(df[f"final_{primary}"])).sum())}
    for where in ("final", "start"):
        s = df[f"{where}_{primary}"].values
        for name, pos in (("fail_vs_success", fail), ("near_miss_vs_success", cat == "near_miss_1to3"),
                          ("miss_gt3_vs_success", cat == "miss_gt3"), ("exploded_vs_success", df.exploded)):
            m = (succ | pos).values
            row[f"auroc_{where}_{name}"] = auroc(s[m], pos.values[m])
    s = df[f"final_{primary}"].values
    ok = df.dft_failed.eq(False).values
    row["spearman_final_sigma_vs_final_F_rmse"] = spearman(s[ok], df.final_rmse_F_comp_kcalmolA.values[ok])
    row["spearman_final_sigma_vs_final_abs_err_E"] = spearman(s[ok], df.final_abs_err_E_kcalmol.values[ok])
    row["spearman_final_sigma_vs_e_res"] = spearman(s[ok], df.e_res_kcalmol.values[ok])
    row["spearman_start_vs_final_sigma"] = spearman(df[f"start_{primary}"].values, s)
    row["median_final_sigma_success"] = float(np.nanmedian(s[succ.values]))
    row["median_final_sigma_fail"] = float(np.nanmedian(s[fail.values]))
    return row


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--archive", required=True, help="paper-data archive root (test_set.csv, ...)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dump, arch, out = Path(a.dump), Path(a.archive), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in json.loads(Path(a.tasks).read_text()) if (dump / f"{t['label']}__meta.json").exists()]
    ts = pd.read_csv(arch / "test_set.csv", usecols=["conformation_id", "moses_id", "nabla_conformation_id",
                                                      "n_heavy_atoms", "contains_S"])
    outcomes = pd.read_csv(arch / "failure_analysis" / "per_optimisation_outcomes.csv")
    evalpc = pd.read_csv(arch / "eval_per_conformation.csv",
                         usecols=["run_key", "n_confs", "conformation_id", "final_energy_mse", "final_force_mse"])

    traj_frames, corr, select, finals, cstats, meta_rows = [], [], [], [], [], []
    for task in tasks:
        label = task["label"]
        meta = json.loads((dump / f"{label}__meta.json").read_text())
        rng = np.random.default_rng(0)
        df, primary, drop = load_traj(dump, task, ts)
        matched = "err_E_kcalmol" if task["method"] == "llpr" else "err_F_max_kcalmolA"
        sigma_cols = [c for c in df.columns if c.startswith("sigma_")]
        ident = {"checkpoint": label, "run_key": task["run_key"], "n_confs": task["n_confs"],
                 "method": task["method"], "group": task["group"], "acq_sigma": primary, "matched_error": matched}
        for r in part_a(df, sigma_cols, primary, matched, rng):
            corr.append({**ident, **r})
        for r in part_b(df, primary, rng):
            r["is_matched_error"] = r["error"] == matched
            select.append({**ident, **r})
        if (dump / f"{label}__final_geom.npz").exists():
            fdf, _ = load_final(dump, task, outcomes, evalpc)
            cstats.append({**ident, **part_c(fdf, primary)})
            finals.append(fdf)
        keep = ["checkpoint", "run_key", "n_confs", "conformation_id", "lmdb_idx", "step", "n_steps_traj",
                "rel_step", "n_atoms", "n_heavy_atoms", "contains_S", "model_ok"]
        df.insert(0, "n_confs", task["n_confs"])
        df.insert(0, "run_key", task["run_key"])
        df.insert(0, "checkpoint", label)
        traj_frames.append(df[keep + [c for c in df.columns if c not in keep
                                      and c not in ("moses_id", "nabla_conformation_id")]])
        mr = {**ident, **drop, "partA_gpu_s": meta.get("partA_gpu_s"), "partC_gpu_s": meta.get("partC_gpu_s"),
              "load_s": meta.get("load_s"), "gpu": meta.get("gpu"), "ckpt": task["ckpt"],
              "n_missing_keys": meta.get("n_missing_keys"), "partC_n_final": meta.get("partC_n_final"),
              "partC_n_final_model_failed": meta.get("partC_n_final_model_failed")}
        for k in ("llpr", "llpr_refit", "llpr_stored_before_refit"):
            if k in meta:
                for kk, v in meta[k].items():
                    mr[f"{k}__{kk}"] = v
        meta_rows.append(mr)
        print(f"[{label}] done", flush=True)

    traj = pd.concat(traj_frames, ignore_index=True)
    traj = traj.rename(columns={"contains_S": "has_S"})
    f64 = traj.select_dtypes("float64").columns.difference(["rel_step"])
    traj[f64] = traj[f64].astype("float32")
    path = out / "dft_traj_sigma.csv"
    traj.to_csv(path, index=False, float_format="%.6g")
    if path.stat().st_size > 200 * 2 ** 20:
        path.unlink()
        traj.to_parquet(out / "dft_traj_sigma.parquet", index=False, compression="zstd", compression_level=15)
    pd.DataFrame(corr).to_csv(out / "dft_traj_correlation.csv", index=False, float_format="%.5g")
    pd.DataFrame(select).to_csv(out / "dft_traj_selection.csv", index=False, float_format="%.5g")
    fin = pd.concat(finals, ignore_index=True).rename(columns={"final_energy_mse": "final_energy_sqerr_ha2",
                                                               "final_force_mse": "final_force_mse_comp_ha2_per_A2"})
    fin.to_csv(out / "final_geometry_sigma.csv", index=False, float_format="%.6g")
    pd.DataFrame(cstats).to_csv(out / "final_sigma_vs_outcome.csv", index=False, float_format="%.5g")
    pd.DataFrame(meta_rows).to_csv(out / "checkpoints_and_gpu_time.csv", index=False, float_format="%.6g")
    print("written to", out)


if __name__ == "__main__":
    main()
