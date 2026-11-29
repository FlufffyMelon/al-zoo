"""Acquisition signal sigma (exactly as the surrogate oracle computes it) for every
uncertainty method, along the DFT reference trajectories and at the start / final
geometry of the NNP eval optimisations. NNP inference only, no DFT.

Generalises mve_traj_error_dump.py (MVE only) to the four acquisition methods:

  method     model output                         oracle signal (GOLF/uncertainty/surrogate_oracles.py)
  mve        (E, F, var_E_atom, var_F_atom)       MVEOracle force branch: scatter-MAX over atoms of var_F_atom
  ens_heads  (E, F, var_E_mol, var_F_atom)        EnsembleHeadsOracle force branch: scatter-MAX of var_F_atom
                                                  (var_F_atom = 1/3 sum_c Var_heads F[i,c])
  de         (E, F, nu, alpha, beta) per atom     DeepEvidentialOracle epistemic branch: scatter-MAX of
                                                  beta / (nu (alpha - 1) + 1e-8)  (ActorDeepEvidential)
  llpr       (E, F, sigma_E_mol)                  LLPROracle: sigma_E per molecule, no reduction

`acq` below is that signal, unchanged (a variance for mve / ens_heads / de, a std for
llpr). The other reductions (mean over atoms, rms) are stored next to it.

LLPR: the covariance / Cholesky / alpha are buffers of the NNP state dict. A task can
take them from another checkpoint (`llpr_buffers_from`: the baseline gets the fit the
run made at the start of cycle 1, stored in light_cp_epoch_24) or refit them with a
replica of GOLF.pipelines._llpr_recompute (`llpr_refit`), i.e. the same disjoint
stratified 10k + 10k base/replay splits, the same seed (42 + iteration), the same
auto-regularised Cholesky and squared-residual alpha.

Per task writes to --out:
  <label>__dft_traj.npz    one row per conformation of the trajectory LMDB (LMDB order)
  <label>__final_geom.npz  one row per eval conformation_id: signal at the final NNP
                           geometry (results.lmdb of the eval) and at the start geometry
  <label>__meta.json       load checks, LLPR buffer stats, GPU seconds per part
All quantities in Hartree / Angstrom units, as the model works in.

Usage: acq_sigma_dump.py --tasks tasks.json --out DIR [--labels a,b] [--parts A,C]
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import lmdb
import numpy as np
import orjson
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data
from torch_scatter import scatter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(Path(__file__).resolve().parent))

from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402

from llpr_fit_eval import _db_length, _open_lmdb, read_lmdb  # noqa: E402
from mve_traj_error_dump import read_traj_meta  # noqa: E402

T0 = time.time()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LL_KEYS = ("ll_covariance", "ll_cholesky", "ll_multiplier", "ll_regularizer")


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- model
def checkpoint_state(path):
    sd = torch.load(path, map_location="cpu")
    return sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd


def lookup(sd, key):
    for k in (f"nnp.{key}", f"module.nnp.{key}"):
        if k in sd:
            return sd[k]
    return None


def build_model(task):
    cfg = OmegaConf.load(task["model_cfg"])
    model = instantiate(cfg.model if "model" in cfg else cfg).to(DEV)
    sd = checkpoint_state(task["ckpt"])
    missing = [k for k in model.state_dict() if lookup(sd, k) is None]
    allowed = [k for k in missing if k.startswith("ll_")] if task["method"] == "llpr" else []
    # load_checkpoint_with_remapping is silent when keys do not match; a half-random
    # model would score garbage, so every non-LLPR key has to be present.
    assert set(missing) == set(allowed), f"{task['label']}: keys missing in checkpoint: {missing[:8]}"
    load_checkpoint_with_remapping(model, task["ckpt"], map_location=DEV, verbose=False)
    info = {"n_model_keys": len(model.state_dict()), "n_missing_keys": len(missing),
            "missing_keys": missing}

    if task.get("llpr_buffers_from"):
        src = checkpoint_state(task["llpr_buffers_from"])
        with torch.no_grad():
            for k in LL_KEYS:
                getattr(model, k).copy_(lookup(src, k).to(getattr(model, k)))
        info["llpr_buffers_from"] = task["llpr_buffers_from"]
    model.eval()
    if task["method"] == "llpr":
        if task.get("llpr_refit"):
            info["llpr_stored_before_refit"] = llpr_stats(model)
            t = time.time()
            info["llpr_refit"] = llpr_recompute_replica(model, **task["llpr_refit"])
            info["llpr_refit"]["gpu_s"] = time.time() - t
        assert model.ll_cholesky.abs().sum() > 0, f"{task['label']}: LLPR Cholesky is all zero"
        info["llpr"] = llpr_stats(model)
    return model, info


def llpr_stats(model):
    return {"alpha": float(model.ll_multiplier), "regularizer": float(model.ll_regularizer),
            "cov_trace": float(model.ll_covariance.trace()),
            "chol_diag_sum": float(model.ll_cholesky.diagonal().sum())}


def llpr_recompute_replica(model, iteration, base_db, buffer_path=None, n_cov=10000, n_cal=10000,
                           base_fraction=0.5, chunk=32, method="squared_residuals"):
    """GOLF.pipelines._llpr_recompute (branch=energy) on one process.

    chunk = min(covariance_batch_size=64, train batch_size=32), as in the run. The run
    shards the covariance sum over 2 ranks; the sum is order-independent up to fp64
    round-off, so one process reproduces it.
    """
    env = _open_lmdb(base_db)
    with env.begin() as txn:
        env_length = _db_length(txn, env)
    env.close()
    replay = []
    if buffer_path:
        buf = torch.load(buffer_path, map_location="cpu", weights_only=False)
        for s in buf["states"][: buf["size"]]:
            replay.append(Data(z=s.z.long(), pos=s.pos.float(),
                               energy=s.energy.reshape(-1)[:1].float(),
                               forces=s.forces.reshape(-1, 3).float()))
    rb_size = len(replay)
    total = n_cov + n_cal
    n_replay_total = min(rb_size, int(round(total * (1.0 - base_fraction))))
    n_base_total = min(env_length, total - n_replay_total)
    cov_share = n_cov / total
    n_base_cov = int(round(n_base_total * cov_share))
    n_replay_cov = int(round(n_replay_total * cov_share))
    rng = np.random.default_rng(seed=42 + iteration)
    base_idx = rng.choice(env_length, size=n_base_total, replace=False) + 1
    replay_idx = (rng.choice(rb_size, size=n_replay_total, replace=False)
                  if n_replay_total > 0 else np.array([], dtype=np.int64))
    base = dict(zip(base_idx.tolist(), read_lmdb(base_db, base_idx)))

    def batches(b_idx, r_idx):
        chunks = [[base[int(i)] for i in b_idx[s:s + chunk]] for s in range(0, len(b_idx), chunk)]
        chunks += [[replay[int(i)] for i in r_idx[s:s + chunk]] for s in range(0, len(r_idx), chunk)]
        for c in chunks:
            yield Batch.from_data_list(c).to(DEV)

    model.reset_covariance()
    with torch.no_grad():
        for b in batches(base_idx[:n_base_cov], replay_idx[:n_replay_cov]):
            model.accumulate_covariance(b)
    model.compute_cholesky()
    model.reset_multiplier()
    res, unc = [], []
    for b in batches(base_idx[n_base_cov:], replay_idx[n_replay_cov:]):
        e, _, s = model(b)
        res.append(e.detach().cpu() - b.energy.detach().cpu())
        unc.append(s.detach().cpu())
    model.calibrate_multiplier(torch.cat(res), torch.cat(unc), method=method, distributed=False)
    return {"iteration": iteration, "seed": 42 + iteration, "base_db": base_db,
            "buffer_path": buffer_path, "rb_size": rb_size,
            "n_cov": int(n_base_cov + n_replay_cov), "n_cal": int(sum(len(r) for r in res)),
            "n_base_cov": n_base_cov, "n_replay_cov": n_replay_cov}


# --------------------------------------------------------------------------- signal
def signals(model, method, batch):
    """Per-molecule acquisition signal + other reductions, model E and F."""
    out = model(batch)
    energy, forces = out[0].detach().reshape(-1), out[1].detach()
    b, n_mol = batch.batch, batch.num_graphs
    r = {}

    def atom_reductions(v, prefix):
        # v: per-atom variance. acq = max over atoms of the variance (the oracle's
        # scatter-max); sigma_* are std-scale versions of the same per-atom values.
        r[f"{prefix}_var_max"] = scatter(v, b, dim=0, dim_size=n_mol, reduce="max")
        r[f"{prefix}_var_mean"] = scatter(v, b, dim=0, dim_size=n_mol, reduce="mean")
        r[f"{prefix}_sigma_mean"] = scatter(v.clamp_min(0).sqrt(), b, dim=0, dim_size=n_mol,
                                            reduce="mean")

    if method in ("mve", "ens_heads"):
        atom_reductions(out[3].detach(), "F")
        r["acq"] = r["F_var_max"]
        if method == "ens_heads":
            r["E_var_heads"] = out[2].detach().reshape(-1)
    elif method == "de":
        nu, alpha, beta = (t.detach() for t in out[2:5])
        epistemic = beta / (nu * (alpha - 1) + 1e-8)        # ActorDeepEvidential.forward
        aleatoric = beta / (alpha - 1 + 1e-8)
        atom_reductions(epistemic, "F")
        r["F_alea_var_max"] = scatter(aleatoric, b, dim=0, dim_size=n_mol, reduce="max")
        r["acq"] = r["F_var_max"]
    elif method == "llpr":
        assert out[2] is not None, "LLPR model returned no uncertainty"
        r["E_sigma"] = out[2].detach().reshape(-1)
        r["acq"] = r["E_sigma"]
    else:
        raise ValueError(method)
    return energy, forces, r


def run_list(model, method, data_list, batch_size, with_truth):
    """Per-molecule arrays over data_list; a molecule the model cannot run on
    (model_ok = 0) gets NaN everywhere."""
    pieces = []  # (offset, n, dict of numpy arrays | None)

    def one(mols):
        batch = Batch.from_data_list(mols).to(DEV)
        energy, forces, r = signals(model, method, batch)
        n, b = len(mols), batch.batch
        r["e_pred"] = energy
        fn = torch.linalg.vector_norm(forces, dim=1)
        r["f_pred_max_atom"] = scatter(fn, b, dim=0, dim_size=n, reduce="max")
        if with_truth:
            r["e_true"] = batch.energy.reshape(-1)
            d = torch.linalg.vector_norm(forces - batch.forces, dim=1)
            r["err_F_mean"] = scatter(d, b, dim=0, dim_size=n, reduce="mean")
            r["err_F_max"] = scatter(d, b, dim=0, dim_size=n, reduce="max")
            r["err_F_rmse_comp"] = scatter(((forces - batch.forces) ** 2).mean(1), b, dim=0,
                                           dim_size=n, reduce="mean").sqrt()
            fa = torch.linalg.vector_norm(batch.forces, dim=1)
            r["f_dft_max_atom"] = scatter(fa, b, dim=0, dim_size=n, reduce="max")
            r["f_dft_fro"] = scatter(fa ** 2, b, dim=0, dim_size=n, reduce="sum").sqrt()
        return {k: v.detach().double().cpu().numpy() for k, v in r.items()}

    for s in range(0, len(data_list), batch_size):
        chunk = data_list[s:s + batch_size]
        try:
            pieces.append((s, len(chunk), one(chunk)))
        except RuntimeError as exc:  # e.g. an exploded geometry the graph code rejects
            log(f"  batch at {s}: {str(exc)[:120]} -> one molecule at a time")
            for i, d in enumerate(chunk):
                try:
                    pieces.append((s + i, 1, one([d])))
                except RuntimeError:
                    pieces.append((s + i, 1, None))
        if (s // batch_size) % 200 == 0:
            log(f"  {s + len(chunk)}/{len(data_list)}")
    n_all = len(data_list)
    keys = sorted({k for _, _, r in pieces if r is not None for k in r})
    out = {k: np.full(n_all, np.nan) for k in keys}
    out["model_ok"] = np.zeros(n_all, dtype=np.int8)
    for off, n, r in pieces:
        if r is None:
            continue
        out["model_ok"][off:off + n] = 1
        for k in keys:
            out[k][off:off + n] = r[k]
    if with_truth:
        out["err_E"] = np.abs(out["e_pred"] - out["e_true"])
    return out


# --------------------------------------------------------------------------- data
def read_raw(path, keys=None):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    out = {}
    with env.begin() as txn:
        it = ((str(k).encode(), txn.get(str(k).encode())) for k in keys) if keys is not None else txn.cursor()
        for k, v in it:
            if v is None or not k.isdigit():
                continue
            try:
                v = zlib.decompress(v)
            except zlib.error:
                pass
            out[int(k)] = orjson.loads(v)
    env.close()
    return out


def geometry_lists(init_db, eval_dir):
    init = read_raw(init_db)
    final = read_raw(Path(eval_dir) / "results.lmdb", sorted(init))
    ids = sorted(init)
    start, fin, has_final = [], [], []
    for cid in ids:
        z = torch.tensor(init[cid]["numbers"], dtype=torch.long)
        start.append(Data(z=z, pos=torch.tensor(init[cid]["positions"], dtype=torch.float).reshape(-1, 3)))
        if cid in final:
            pos = torch.tensor(final[cid]["positions"], dtype=torch.float).reshape(-1, 3)
            assert pos.shape[0] == z.numel(), f"conformation {cid}: atom count mismatch"
            fin.append(Data(z=z, pos=pos))
            has_final.append(True)
        else:
            has_final.append(False)
    return np.array(ids), start, fin, np.array(has_final)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--labels", default="")
    p.add_argument("--parts", default="A,C")
    p.add_argument("--traj-db", default=str(PROJECT_ROOT / "data" / "test_trajectories.lmdb"))
    p.add_argument("--init-db", default=str(PROJECT_ROOT / "data" / "test_trajectories_initial.lmdb"))
    p.add_argument("--batch-size", type=int, default=64)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(Path(a.tasks).read_text())
    if a.labels:
        keep = a.labels.split(",")
        tasks = [t for t in tasks if t["label"] in keep]
    parts = set(a.parts.split(","))
    log(f"device={DEV} {torch.cuda.get_device_name(0) if DEV == 'cuda' else ''}; {len(tasks)} tasks; parts {parts}")

    traj = None
    if "A" in parts:
        traj = [d for d in read_lmdb(a.traj_db) if hasattr(d, "forces")]
        lmdb_idx = np.array([int(d.id) for d in traj], dtype=np.int64)
        traj_meta = dict(lmdb_idx=lmdb_idx, n_atoms=np.array([d.z.numel() for d in traj]),
                         **read_traj_meta(a.traj_db, lmdb_idx))
        log(f"[data] {len(traj)} trajectory conformations")

    for task in tasks:
        label = task["label"]
        if (out / f"{label}__meta.json").exists():
            log(f"[skip] {label}: done")
            continue
        log(f"===== {label}: {task['method']} {task['ckpt']}")
        t = time.time()
        model, info = build_model(task)
        info.update(task=task, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
                    load_s=time.time() - t)
        log(f"  loaded: {json.dumps({k: v for k, v in info.items() if k.startswith('llpr')})}")
        if "A" in parts:
            t = time.time()
            r = run_list(model, task["method"], traj, a.batch_size, with_truth=True)
            np.savez_compressed(out / f"{label}__dft_traj.npz", **traj_meta, **r)
            info["partA_gpu_s"] = time.time() - t
            log(f"  part A {info['partA_gpu_s']:.0f}s; median acq {np.median(r['acq']):.3e}")
        if "C" in parts and task.get("eval_dir"):
            t = time.time()
            ids, start, fin, has_final = geometry_lists(a.init_db, task["eval_dir"])
            rs = run_list(model, task["method"], start, a.batch_size, with_truth=False)
            rf = run_list(model, task["method"], fin, a.batch_size, with_truth=False)
            res = {"conformation_id": ids, "has_final_geometry": has_final}
            for k, v in rs.items():
                res[f"start__{k}"] = v
            for k, v in rf.items():
                full = np.full(len(ids), np.nan)
                full[has_final] = v
                res[f"final__{k}"] = full
            np.savez_compressed(out / f"{label}__final_geom.npz", **res)
            info["partC_gpu_s"] = time.time() - t
            info["partC_n_final"] = int(has_final.sum())
            info["partC_n_final_model_failed"] = int((rf["model_ok"] == 0).sum())
            log(f"  part C {info['partC_gpu_s']:.0f}s; {has_final.sum()} final geometries")
        (out / f"{label}__meta.json").write_text(json.dumps(info, indent=1, default=str))
        del model
        torch.cuda.empty_cache()
    log("all done")


if __name__ == "__main__":
    main()
