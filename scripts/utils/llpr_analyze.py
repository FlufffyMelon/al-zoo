"""Offline exploration of LLPR sigma variants from dumped last-layer features.

Consumes the .npz written by llpr_diagnose.py and compares normalisation choices
for the covariance and for the uncertainty, since that pairing is what decides
whether sigma tracks the true error. Pure numpy/scipy — no GPU, no torch.
"""
import argparse

import numpy as np


def _rank(a):
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=np.float64)
    r[order] = np.arange(len(a), dtype=np.float64)
    # average ranks for ties
    s = a[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def _pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    return float((x @ y) / np.sqrt((x @ x) * (y @ y)))


def _kendall_tau_b(x, y):
    n = len(x)
    dx = np.sign(x[:, None] - x[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(n, 1)
    a, b = dx[iu], dy[iu]
    conc = float((a * b).sum())
    n0 = len(a)
    n1 = float((a == 0).sum())
    n2 = float((b == 0).sum())
    return conc / np.sqrt((n0 - n1) * (n0 - n2))


def cholesky_auto(C):
    """Lower Cholesky of 0.5*(C+C.T) + r*I, smallest r that succeeds."""
    C = 0.5 * (C + C.T)
    K = C.shape[0]
    r = 1e-20
    while r < 1e16:
        try:
            L = np.linalg.cholesky(C + r * np.eye(K))
            return L, r
        except np.linalg.LinAlgError:
            r *= 10.0
    raise RuntimeError("not PD")


def sigma_from(L, f):
    """sqrt(f^T C^-1 f) per row, via triangular solve."""
    v = np.linalg.solve(L, f.T)  # L is lower triangular
    return np.sqrt((v ** 2).sum(axis=0))


def alpha_squared_residuals(resid, sigma):
    return float(np.sqrt(np.mean((resid / sigma) ** 2)))


def corr(x, y):
    return (
        _pearson(x, y),
        _pearson(_rank(x), _rank(y)),
        _kendall_tau_b(x, y),
    )


def report(name, sigma_test, err_test, n_test):
    """Print correlations for total-energy and per-atom views."""
    p, s, k = corr(sigma_test, err_test)
    pa_sig = sigma_test / n_test
    pa_err = err_test / n_test
    p2, s2, k2 = corr(pa_sig, pa_err)
    ratio = float(np.mean(err_test ** 2) / np.mean(sigma_test ** 2))
    print(
        f"{name:<34} total: r={p:+.3f} rho={s:+.3f} tau={k:+.3f} | "
        f"per-atom: r={p2:+.3f} rho={s2:+.3f} tau={k2:+.3f} | <MSE>/<s2>={ratio:.2f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    args = ap.parse_args()
    d = np.load(args.npz)

    f_cov, n_cov = d["cov_f"].astype(np.float64), d["cov_n"].astype(np.float64)
    f_cal, n_cal = d["cal_f"].astype(np.float64), d["cal_n"].astype(np.float64)
    f_tst, n_tst = d["test_f"].astype(np.float64), d["test_n"].astype(np.float64)
    r_cal = (d["cal_epred"] - d["cal_etrue"]).astype(np.float64)
    r_tst = (d["test_epred"] - d["test_etrue"]).astype(np.float64)
    e_tst = np.abs(r_tst)

    K = f_cov.shape[1]
    print(f"K={K}  N_cov={len(f_cov)}  N_cal={len(f_cal)}  N_test={len(f_tst)}")
    print(f"n_atoms: cov {n_cov.min():.0f}-{n_cov.max():.0f}, "
          f"test {n_tst.min():.0f}-{n_tst.max():.0f}")
    print(f"test |err| eV: mean={e_tst.mean():.6f} median={np.median(e_tst):.6f} "
          f"max={e_tst.max():.6f}  exact-zeros={int((e_tst == 0).sum())}")
    print(f"feature norms: cov mean={np.linalg.norm(f_cov, axis=1).mean():.4f} "
          f"test mean={np.linalg.norm(f_tst, axis=1).mean():.4f}")
    print(f"corr(|err|, n_atoms) on test: {corr(e_tst, n_tst)[0]:+.3f}")
    print(f"corr(||f||, n_atoms) on test: "
          f"{corr(np.linalg.norm(f_tst, axis=1), n_tst)[0]:+.3f}")

    # Conditioning of the two candidate covariances.
    for tag, F in [("raw f", f_cov), ("f/n", f_cov / n_cov[:, None])]:
        C = F.T @ F
        ev = np.linalg.eigvalsh(0.5 * (C + C.T))
        print(f"cov[{tag}] eigenvalues: min={ev.min():.3e} max={ev.max():.3e} "
              f"cond={ev.max() / max(ev.min(), 1e-300):.3e}")

    print()
    variants = {
        # (covariance features, uncertainty features)
        "cov=f/n, unc=f/n  (current)": (f_cov / n_cov[:, None], f_cal / n_cal[:, None], f_tst / n_tst[:, None]),
        "cov=f/n, unc=f    (metatrain)": (f_cov / n_cov[:, None], f_cal, f_tst),
        "cov=f,   unc=f": (f_cov, f_cal, f_tst),
    }
    for name, (Fc, Fcal, Ft) in variants.items():
        L, r = cholesky_auto(Fc.T @ Fc)
        s_cal = sigma_from(L, Fcal)
        s_tst = sigma_from(L, Ft)
        a = alpha_squared_residuals(r_cal, s_cal)
        report(f"{name} [r={r:.0e}, a={a:.3g}]", a * s_tst, e_tst, n_tst)

    # Is there ANY signal in the 25-dim feature space? Upper bound: fit |err|
    # from the features directly on the calibration split, score on test.
    print()
    Xc = np.hstack([f_cal, np.ones((len(f_cal), 1))])
    Xt = np.hstack([f_tst, np.ones((len(f_tst), 1))])
    beta, *_ = np.linalg.lstsq(Xc, np.log(np.abs(r_cal) + 1e-12), rcond=None)
    pred = Xt @ beta
    p, s, k = corr(pred, np.log(e_tst + 1e-12))
    print(f"oracle upper bound (linear fit of log|err| on f): "
          f"r={p:+.3f} rho={s:+.3f} tau={k:+.3f}")


if __name__ == "__main__":
    main()
