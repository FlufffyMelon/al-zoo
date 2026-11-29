"""Pre-test of delta-sigma acquisition on DFT reference trajectories.

Reads the per-conformation dumps of mve_traj_error_dump.py and asks, for the
classic force-head MVE:

  1. Does sigma_F track the TRUE force error within a trajectory?
     (per-trajectory Spearman, median over trajectories)
  2. Does the CHANGE of sigma track the change of error?
     (pooled Spearman of sigma_t - sigma_ref vs err_t - err_ref, ref = step 0 / 1,
      next to the pooled Spearman of the absolute values, which mixes in molecules)
  3. Retrospective acquisition: on steps 2..50 of every trajectory (the window the
     AL loop flags in), pick a conformation with
       abs   : first step with sigma_t > thr
       diff0 : first step with sigma_t - sigma_0 > thr
       diff1 : first step with sigma_t - sigma_1 > thr
       random: step s ~ 1/(s-1), i.e. the RandomOracle profile
     each threshold set so the same share of trajectories is flagged, and compare
     the TRUE error of what each rule picks.

Usage: python analyze_delta_sigma.py results/mve_traj_error/*.npz
"""
import json
import sys

import numpy as np

STEP_MIN, STEP_MAX = 2, 50          # AL flags from step 2; train TL = 50
SHARES = (0.05, 0.20)               # share of trajectories flagged
N_RANDOM_DRAWS = 200


def rank(a):
    r = np.empty(len(a))
    r[np.argsort(a, kind="stable")] = np.arange(len(a))
    return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    return float(np.corrcoef(rank(a[ok]), rank(b[ok]))[0, 1])


def trajectories(z):
    """Split rows into contiguous trajectories (iteration resets to 0)."""
    it = z["iteration"]
    starts = np.flatnonzero(np.r_[True, it[1:] <= it[:-1]])
    ends = np.r_[starts[1:], len(it)]
    return [np.arange(s, e) for s, e in zip(starts, ends)]


def analyse(path, sig_key="sigma_F_max", err_key="err_F_max"):
    z = dict(np.load(path))
    trajs = [t for t in trajectories(z) if len(t) > STEP_MIN]
    sig, err, it = z[sig_key].astype(float), z[err_key].astype(float), z["iteration"]
    out = {"file": path, "signal": sig_key, "error": err_key,
           "n_conformations": int(len(sig)), "n_trajectories": len(trajs)}

    # 1. within-trajectory tracking
    rho_in = [spearman(sig[t], err[t]) for t in trajs if len(t) >= 10]
    out["within_traj_spearman_median"] = float(np.nanmedian(rho_in))
    out["within_traj_spearman_p25_p75"] = np.nanpercentile(rho_in, [25, 75]).round(3).tolist()

    # share of log-variance explained by trajectory identity, for sigma and error
    def share(x):
        lx = np.log(np.maximum(x, 1e-30))
        means = np.array([lx[t].mean() for t in trajs])
        within = np.mean([lx[t].var() for t in trajs])
        return float(means.var() / (means.var() + within))
    out["share_var_trajectory_sigma"] = share(sig)
    out["share_var_trajectory_error"] = share(err)

    # 2. pooled: absolute vs change from the trajectory's reference step
    out["pooled_spearman_abs"] = spearman(sig, err)
    for ref in (0, 1):
        ds, de = [], []
        for t in trajs:
            if len(t) <= ref + 1:
                continue
            ds.append(sig[t][ref + 1:] - sig[t][ref])
            de.append(err[t][ref + 1:] - err[t][ref])
        out[f"pooled_spearman_delta_ref{ref}"] = spearman(np.concatenate(ds), np.concatenate(de))

    # 3. retrospective acquisition on steps 2..50
    windows = []
    for t in trajs:
        w = t[(it[t] >= STEP_MIN) & (it[t] <= STEP_MAX)]
        if len(w):
            windows.append((t, w))
    err_all = np.concatenate([err[w] for _, w in windows])
    pct = lambda x: float((err_all < x).mean() * 100)          # noqa: E731
    top10 = np.quantile(err_all, 0.9)

    def scores(rule, t, w):
        if rule == "abs":
            return sig[w]
        ref = 0 if rule == "diff0" else 1
        return sig[w] - sig[t][ref]

    sel = {}
    for share_ in SHARES:
        res = {}
        for rule in ("abs", "diff0", "diff1"):
            mx = np.array([scores(rule, t, w).max() for t, w in windows])
            thr = np.quantile(mx, 1 - share_)
            picked, within_pct, steps = [], [], []
            for (t, w), m in zip(windows, mx):
                if m <= thr:
                    continue
                s = scores(rule, t, w)
                k = int(np.argmax(s > thr))               # first crossing
                picked.append(err[w][k])
                within_pct.append(float((err[w] < err[w][k]).mean() * 100))
                steps.append(int(it[w][k]))
            picked = np.array(picked)
            res[rule] = {
                "n_picked": int(len(picked)),
                "mean_err": float(picked.mean()),
                "median_err_percentile_pooled": float(np.median([pct(x) for x in picked])),
                "frac_in_top10pct_err": float((picked > top10).mean()),
                "median_within_traj_err_percentile": float(np.median(within_pct)),
                "median_step": float(np.median(steps)),
            }
        # random: same number of trajectories, step ~ 1/(s-1) over what the trajectory has
        rng = np.random.default_rng(0)
        n_pick = res["abs"]["n_picked"]
        means, tops, within = [], [], []
        for _ in range(N_RANDOM_DRAWS):
            idx = rng.choice(len(windows), size=n_pick, replace=False)
            vals = []
            for i in idx:
                t, w = windows[i]
                p = 1.0 / (it[w] - 1.0)
                k = rng.choice(len(w), p=p / p.sum())
                vals.append(err[w][k])
                within.append(float((err[w] < err[w][k]).mean() * 100))
            vals = np.array(vals)
            means.append(vals.mean()); tops.append((vals > top10).mean())
        res["random"] = {
            "n_picked": n_pick,
            "mean_err": float(np.mean(means)),
            "mean_err_p5_p95_over_draws": np.percentile(means, [5, 95]).tolist(),
            "frac_in_top10pct_err": float(np.mean(tops)),
            "median_within_traj_err_percentile": float(np.median(within)),
        }
        sel[f"share_{share_}"] = res
    out["selection"] = sel
    return out


if __name__ == "__main__":
    results = []
    for path in sys.argv[1:]:
        for sk, ek in (("sigma_F_max", "err_F_max"), ("sigma_F_mean", "err_F_mean")):
            results.append(analyse(path, sk, ek))
    print(json.dumps(results, indent=1))
