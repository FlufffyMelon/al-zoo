import os

import hydra
import wandb
from GOLF import evaluate, train_baseline, train_GOLF, train_GOLF_integrated
from GOLF.utils import check_cfg_parameters, seed_everything
from omegaconf import DictConfig, OmegaConf

OmegaConf.register_new_resolver("to_int", lambda x: int(x))


@hydra.main(config_path="./configs", config_name=None, version_base="1.2")
def main(config: DictConfig):
    local_rank = int(os.environ["LOCAL_RANK"])
    if local_rank == 0:
        wandb.login()
    check_cfg_parameters(config)
    if config.get("seed"):
        seed_everything(config.seed)
    if config.job_type == "train_baseline":
        train_baseline(config)
    elif config.job_type == "GOLF":
        train_GOLF(config)
    elif config.job_type == "GOLF_integrated":
        train_GOLF_integrated(config)
    elif config.job_type == "evaluate":
        evaluate(config)


if __name__ == "__main__":
    main()
