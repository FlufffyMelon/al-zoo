"""Smoke test for the LLPR active-learning stack.

Composes the real training config, instantiates model/actor/oracle/dataset, and
runs `_llpr_recompute` end-to-end against the real LMDB — including the case
where the replay buffer is non-empty, so the stratified split and the top-up
path are both exercised. Needs a GPU but no DFT server.

Works for both LLPR branches; pass ``--config train_GOLF_llpr_force_prod5k`` to
exercise the force branch (sigma_F, feature Jacobian) instead of the energy one.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

# Same custom resolver run.py registers; the configs interpolate ${to_int:...}.
OmegaConf.register_new_resolver("to_int", lambda x: int(x), replace=True)

os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from GOLF.pipelines import _llpr_recompute  # noqa: E402
from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="train_GOLF_llpr_prod5k")
    p.add_argument("--n-samples", type=int, default=256,
                   help="Covariance and calibration split size (each).")
    p.add_argument("--timing-repeats", type=int, default=5,
                   help="Oracle calls timed to estimate the per-env-step cost.")
    p.add_argument("--timing-chunks", default=None,
                   help="Comma-separated Jacobian chunk sizes to time (forces branch); "
                        "0 means all feature components in one batched backward.")
    args = p.parse_args()

    cfg_dir = os.path.join(REPO, "configs")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg = compose(config_name=args.config)

    branch = str(cfg.llpr.get("branch", "energy"))
    print(f"[smoke] config composed OK: {args.config} (branch={branch})")
    print(f"[smoke] llpr cfg: {dict(cfg.llpr)}")

    device = torch.device("cuda")
    actor = instantiate(cfg.actor).to(device)
    nnp = actor.nnp
    K = nnp.ll_covariance.shape[0]
    print(f"[smoke] actor instantiated; ll_covariance {tuple(nnp.ll_covariance.shape)} "
          f"dtype={nnp.ll_covariance.dtype}")
    assert K == cfg.model.node_latent_dim, (
        f"expected K == node_latent_dim ({cfg.model.node_latent_dim}), got {K}"
    )
    assert nnp.ll_covariance.dtype == torch.float64, "covariance must be float64"

    load_checkpoint_with_remapping(nnp, cfg.load_baseline[0], map_location="cpu")
    actor = actor.to(device)
    print("[smoke] baseline checkpoint loaded")

    surrogate_oracle = instantiate(cfg.surrogate_oracle, model=actor)
    print(f"[smoke] oracle: {type(surrogate_oracle).__name__}")

    train_dataset = instantiate(cfg.data.train_dataset)
    print(f"[smoke] dataset: env_len={train_dataset.env.get_db_length()} "
          f"rb_size={train_dataset.replay_buffer.size} "
          f"batch_size={train_dataset.batch_size}")

    # Shrink the sample counts so the smoke test is quick; the split arithmetic
    # is identical, just scaled down.
    cfg.llpr.n_covariance_samples = args.n_samples
    cfg.llpr.n_calibration_samples = args.n_samples

    for label in ["empty replay buffer (iteration 0)", "populated replay buffer"]:
        if label.startswith("populated"):
            # Seed the buffer with real env samples so the stratified path runs.
            # The env holds at most n_parallel (== batch_size) molecules, so the
            # seeding must be chunked exactly like the real fetch path.
            n_seed = int(train_dataset.batch_size)
            for start in range(0, 128, n_seed):
                samples = train_dataset._fetch_env_samples(
                    np.arange(start + 1, start + 1 + n_seed)
                )
                train_dataset.replay_buffer.add_samples(samples)
            print(f"[smoke] seeded replay buffer -> size={train_dataset.replay_buffer.size}")

        print(f"\n[smoke] === _llpr_recompute with {label} ===")
        _llpr_recompute(
            cfg=cfg,
            actor=actor,
            train_dataset=train_dataset,
            local_rank=0,
            world_size=1,
            logger=None,
            iteration=0,
        )
        if branch == "forces":
            chol, reg, alpha = (nnp.ll_force_cholesky,
                                float(nnp.ll_force_regularizer.item()),
                                float(nnp.ll_force_multiplier.item()))
        else:
            chol, reg, alpha = (nnp.ll_cholesky,
                                float(nnp.ll_regularizer.item()),
                                float(nnp.ll_multiplier.item()))
        print(f"[smoke] cholesky nonzero={bool(chol.abs().sum() > 0)}, "
              f"regularizer={reg:.1e}, alpha={alpha:.6g}")
        assert chol.abs().sum() > 0, "Cholesky was not computed"
        assert np.isfinite(alpha) and alpha > 0, f"bad alpha: {alpha}"

    # The oracle must now produce a usable per-molecule sigma.
    n_parallel = int(train_dataset.batch_size)
    mols = train_dataset._fetch_env_samples(np.arange(1, n_parallel + 1))
    unc = surrogate_oracle.calculate_uncertainty(mols)
    print(f"\n[smoke] oracle sigma: shape={tuple(unc.shape)} "
          f"min={unc.min():.4e} median={unc.median():.4e} max={unc.max():.4e}")
    assert unc.shape[0] == len(mols)
    assert torch.isfinite(unc).all(), "non-finite sigma"

    # The oracle runs once per environment step during collection, so its cost
    # sets the slowdown of the whole AL run — measure it here, not in production.
    chunks = [int(c) for c in args.timing_chunks.split(",")] if args.timing_chunks else [
        int(getattr(surrogate_oracle, "jacobian_chunk_size", 0))
    ]
    for chunk in chunks:
        if hasattr(surrogate_oracle, "jacobian_chunk_size"):
            surrogate_oracle.jacobian_chunk_size = chunk
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.timing_repeats):
            surrogate_oracle.calculate_uncertainty(mols)
        torch.cuda.synchronize()
        per_call = (time.perf_counter() - t0) / args.timing_repeats
        print(f"[smoke] oracle cost (chunk={chunk}): {per_call:.3f} s per call on "
              f"{n_parallel} molecules, peak GPU mem "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    print("\n[smoke] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
