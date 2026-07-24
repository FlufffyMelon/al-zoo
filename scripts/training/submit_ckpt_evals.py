"""Submit per-checkpoint DFT evals of a finished GOLF-MVE run to MLSpace (1 GPU each).

Run where `GOLF-launcher.ipynb` works (i.e. where `import client_lib` succeeds) —
NOT the laptop or the sr006 login node, where client_lib is absent.

For each epoch argument this writes a tiny wrapper under ckpt_eval_jobs/ that bakes
EVAL_RUN_DIR + EVAL_EPOCH and execs run_MLSpace_eval_ckpt.sh, then registers it as a
1-GPU MLSpace Job. Each eval isolates its artifacts under
  <RUN_DIR>/evals/ep<EP>/  (metrics.txt, results.lmdb, evaluation_config.json, wandb)

Usage (the 20 checkpoints are epochs 24,48,...,480; run in two batches):
    # batch 1 — every other starting from the first (10):
    python submit_ckpt_evals.py 24 72 120 168 216 264 312 360 408 456
    # batch 2 — the remaining 10:
    python submit_ckpt_evals.py 48 96 144 192 240 288 336 384 432 480
"""
import os
import sys

import client_lib

DOCKER_PATH = "cr.ai.cloud.ru/e7d67309-782a-44cf-b5fe-4f8349b3b50f/golf_env:openmm"
REGION = "SR006"
INSTANCE_EVAL = "a100plus.1gpu.80vG.12C.96G"

SCRIPTS_DIR = "/home/jovyan/semenchuk/al-zoo/scripts/training"
RUNNER = os.path.join(SCRIPTS_DIR, "run_MLSpace_eval_ckpt.sh")
JOBS_DIR = os.path.join(SCRIPTS_DIR, "ckpt_eval_jobs")

# The finished run whose checkpoints we are evaluating.
RUN_DIR = os.environ.get(
    "EVAL_RUN_DIR",
    "/home/jovyan/semenchuk/al-zoo/results/"
    "golf_mve_adaptive_buf1_bs50k_epc24_q95_2026_07_10_10_05_51_42",
)


def write_wrapper(epoch: int) -> str:
    """Generate the per-epoch job body and return its path."""
    ckpt = os.path.join(RUN_DIR, f"light_cp_epoch_{epoch}_nnp")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    os.makedirs(JOBS_DIR, exist_ok=True)
    path = os.path.join(JOBS_DIR, f"eval_ep{epoch}.sh")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            "#!/bin/bash\n"
            f"# Auto-generated: DFT eval of {os.path.basename(ckpt)}. Do not edit;\n"
            "# regenerate via submit_ckpt_evals.py.\n"
            "set -e\n"
            f"export EVAL_RUN_DIR={RUN_DIR}\n"
            f"export EVAL_EPOCH={epoch}\n"
            f"exec {RUNNER}\n"
        )
    os.chmod(path, 0o755)
    return path


def submit_epoch(epoch: int):
    script = write_wrapper(epoch)
    job = client_lib.Job(
        script,
        base_image=DOCKER_PATH,
        type="binary",
        n_workers=1,
        processes_per_worker=1,
        region=REGION,
        job_desc=f"golf-mve-adaptive eval ep{epoch}",
        instance_type=INSTANCE_EVAL,
    )
    result = job.submit()
    print(f"submitted eval ep{epoch} -> {result}")
    return job


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    epochs = [int(a) for a in sys.argv[1:]]
    jobs = [submit_epoch(ep) for ep in epochs]
    print(f"submitted {len(jobs)} eval job(s): {epochs}")
