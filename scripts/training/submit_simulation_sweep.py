"""Submit one MLSpace job per hyperparameter combination for AL simulation sweep."""

import itertools
import os
import stat

DOCKER_PATH = "cr.ai.cloud.ru/e7d67309-782a-44cf-b5fe-4f8349b3b50f/golf_env:openmm"
REGION = "SR006"
INSTANCE_TYPE = "a100plus.2gpu.80vG.24C.364G"
RUN_SCRIPT = "/home/jovyan/semenchuk/al-zoo/scripts/training/run_MLSpace_simulate.sh"
WRAPPER_DIR = "/home/jovyan/semenchuk/al-zoo/scripts/training/_sweep"

DRY_RUN = True

SWEEP = {
    "SIM_BASE_LR": [5e-5, 1e-4],
    "SIM_NUM_EPOCHS_PER_CYCLE": [3, 5],
    "SIM_REPLAY_BUFFER_SAMPLE_PCT": [0.5, 1.0],
}


def make_slug(combo: dict) -> str:
    lr = combo["SIM_BASE_LR"]
    ep = combo["SIM_NUM_EPOCHS_PER_CYCLE"]
    pct = combo["SIM_REPLAY_BUFFER_SAMPLE_PCT"]
    return f"lr{lr}_ep{ep}_pct{pct}"


def write_wrapper(path: str, combo: dict, exp_name: str) -> None:
    lines = ["#!/bin/bash\n"]
    for key, val in combo.items():
        lines.append(f'export {key}="{val}"\n')
    lines.append(f'export SIM_EXP_NAME="{exp_name}"\n')
    lines.append(f"exec {RUN_SCRIPT}\n")
    with open(path, "w") as f:
        f.writelines(lines)
    os.chmod(path, 0o755)


if __name__ == "__main__":
    if not DRY_RUN:
        import client_lib

    os.makedirs(WRAPPER_DIR, exist_ok=True)

    keys = list(SWEEP.keys())
    for values in itertools.product(*SWEEP.values()):
        combo = dict(zip(keys, values))
        slug = make_slug(combo)
        exp_name = f"golf_mve_sim_{slug}"
        wrapper_path = os.path.join(WRAPPER_DIR, f"run_{slug}.sh")
        write_wrapper(wrapper_path, combo, exp_name)

        if DRY_RUN:
            print(f"[dry-run] would submit slug={slug}  wrapper={wrapper_path}")
        else:
            job = client_lib.Job(
                wrapper_path,
                base_image=DOCKER_PATH,
                type="binary",
                n_workers=1,
                processes_per_worker=1,
                region=REGION,
                job_desc=f"GOLF AL sim {slug}",
                instance_type=INSTANCE_TYPE,
            )
            result = job.submit()
            print(f"submitted slug={slug}  job_id={result}")
