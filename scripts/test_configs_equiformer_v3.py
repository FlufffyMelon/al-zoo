"""Compose and instantiate the materials configs without launching a run.

Catches Hydra wiring mistakes (bad _target_, unresolved interpolations, missing
defaults) that would otherwise only surface minutes into a job.

    python scripts/test_configs_equiformer_v3.py --db-path /path/to/aselmdb_uncorrected_total_energy
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.core.hydra_config import HydraConfig  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not OmegaConf.has_resolver("to_int"):
    OmegaConf.register_new_resolver("to_int", lambda x: int(x))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", required=True)
    args = parser.parse_args()

    overrides = [
        f"db_path={args.db_path}",
        f"eval_db_path={args.db_path}",
        # Shrink so instantiation is quick; architecture wiring is what matters.
        "model.num_layers=2",
        "model.num_channels=32",
        "model.attn_hidden_channels=16",
        "model.ffn_hidden_channels=32",
        "model.lmax=2",
        "model.gradient_checkpointing_block_list=[0,0]",
    ]

    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.2"):
        for config_name in (
            "train_GOLF_equiformer_v3_mve",
            "train_baseline_equiformer_v3_mve",
        ):
            print(f"\n=== {config_name} ===")
            # return_hydra_config + set_config so ${hydra:runtime.cwd} resolves;
            # the compose() API does not populate HydraConfig on its own.
            cfg = compose(
                config_name=config_name,
                overrides=overrides,
                return_hydra_config=True,
            )
            HydraConfig.instance().set_config(cfg)

            # Force every interpolation to resolve.
            with open_dict(cfg):
                resolved = cfg.copy()
                resolved.pop("hydra", None)
            OmegaConf.to_container(resolved, resolve=True)
            print("PASS  composes and all interpolations resolve")

            assert cfg.actor._target_ == "GOLF.GOLF_actor.ActorMVE", cfg.actor._target_
            assert cfg.model._target_ == "GOLF.models.EquiformerV3MVE", cfg.model._target_
            assert cfg.model.direct_prediction is False, "expected gradient forces"
            assert cfg.model.use_pbc is True
            assert cfg.model.return_force_variance is True
            assert cfg.model.avg_num_nodes == 1
            print("PASS  actor/model targets and key flags")

            model = instantiate(cfg.model)
            n_params = sum(p.numel() for p in model.parameters())
            assert hasattr(model, "force_variance_nn"), "MVE force head missing"
            print(f"PASS  model instantiates ({n_params:,} params, scaled-down)")

            # The actor wraps the model; nnp is interpolated from ${model}.
            actor = instantiate(cfg.actor, nnp=model, device="cpu")
            assert type(actor).__name__ == "ActorMVE", type(actor).__name__
            print("PASS  ActorMVE instantiates around the model")

            train_ds = instantiate(cfg.data.train_dataset)
            print(f"PASS  train_dataset: {type(train_ds).__name__}")

            if config_name == "train_GOLF_equiformer_v3_mve":
                assert (
                    cfg.genuine_oracle._target_ == "GOLF.env.DFTOracle"
                ), cfg.genuine_oracle._target_
                assert cfg.genuine_oracle.atomrefs is None, (
                    "molecular atomrefs must not be applied to VASP PBE energies"
                )
                assert cfg.genuine_oracle.wait_data_timeout > 3600
                assert (
                    cfg.surrogate_oracle._target_
                    == "GOLF.uncertainty.surrogate_oracles.MVEOracle"
                )
                print("PASS  VASP genuine oracle + MVE surrogate oracle wired")

                env = instantiate(cfg.wrapper.env)
                assert type(env).__name__ == "AseLmdbOptimizationWrapper"
                assert abs(env.energy_scale - 0.03674932217565499) < 1e-12, (
                    f"energy_scale={env.energy_scale}, expected eV->Hartree"
                )
                print(f"PASS  env: {type(env).__name__}, eV->Hartree scaling applied")

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
