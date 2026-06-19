"""Submit autoresearch experiment jobs to MLSpace.

Run this in the same environment where `GOLF-launcher.ipynb` works (i.e. where
`import client_lib` succeeds). The per-experiment `.sh` files are the JOB BODY;
this script is what actually registers them on MLSpace via Job(...).submit().
Do NOT run the `.sh` files directly — that only executes the workload locally.

Usage (CLI):
    python submit.py finetune exp01 exp02 exp03 exp04 exp05   # 2-GPU each
    python submit.py eval     exp01                           # 1-GPU each

Or from a notebook cell:
    from submit import submit_experiment
    submit_experiment("finetune", "exp01")
"""
import os
import sys

import client_lib

DOCKER_PATH = "cr.ai.cloud.ru/e7d67309-782a-44cf-b5fe-4f8349b3b50f/golf_env:openmm"
REGION = "SR006"
EXPERIMENTS_DIR = "/home/jovyan/semenchuk/al-zoo/autoresearch/experiments"

# finetune uses 2 GPUs (torchrun nproc_per_node=2); eval uses 1 GPU.
INSTANCE_FINETUNE = "a100plus.2gpu.80vG.24C.364G"
INSTANCE_EVAL = "a100plus.1gpu.80vG.12C.96G"


def submit_experiment(phase: str, exp_id: str):
    assert phase in ("finetune", "eval"), f"phase must be finetune|eval, got {phase}"
    script = os.path.join(EXPERIMENTS_DIR, exp_id, f"{phase}.sh")
    if not os.path.exists(script):
        raise FileNotFoundError(script)
    instance = INSTANCE_FINETUNE if phase == "finetune" else INSTANCE_EVAL
    job = client_lib.Job(
        script,
        base_image=DOCKER_PATH,
        type="binary",
        n_workers=1,
        processes_per_worker=1,
        region=REGION,
        job_desc=f"autoresearch {exp_id} {phase}",
        instance_type=instance,
    )
    result = job.submit()
    print(f"submitted {exp_id} {phase} -> {result}")
    return job


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("finetune", "eval"):
        print(__doc__)
        sys.exit(1)
    phase = sys.argv[1]
    jobs = [submit_experiment(phase, exp_id) for exp_id in sys.argv[2:]]
