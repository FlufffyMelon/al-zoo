"""Compose and instantiate the materials configs without launching a run.

Catches Hydra wiring mistakes (bad _target_, unresolved interpolations, missing
defaults) that would otherwise only surface minutes into a job.

    python scripts/test_configs_equiformer_v3.py --db-path /path/to/aselmdb_uncorrected_total_energy
"""

import argparse
import os
import sys

import torch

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
            "train_baseline_equiformer_v3_mve_stress",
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

            stress_run = config_name.endswith("_stress")

            assert cfg.actor._target_ == "GOLF.GOLF_actor.ActorMVE", cfg.actor._target_
            assert cfg.model._target_ == "GOLF.models.EquiformerV3MVE", cfg.model._target_
            # The stress config is direct on purpose: `stress_block` only exists
            # in that mode, and it is the head the checkpoint has to carry.
            assert cfg.model.direct_prediction is stress_run, (
                f"direct_prediction={cfg.model.direct_prediction} for {config_name}"
            )
            assert cfg.model.regress_stress is stress_run, cfg.model.regress_stress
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

            if stress_run:
                # The stress term is only legal against a model that regresses
                # stress; GOLFTrainer refuses the combination, so a config that
                # sets one without the other fails minutes into a run.
                assert (
                    cfg.trainer.stress_loss.loss._target_
                    == "GOLF.models.losses.MSELoss"
                ), cfg.trainer.stress_loss
                assert cfg.trainer.stress_loss_coef > 0, cfg.trainer.stress_loss_coef
                # AMP is legal here (direct forces) but must not be on by
                # default: this run is meant to be comparable with the
                # stress-free baseline, which trains in fp32.
                assert cfg.use_amp is False, cfg.use_amp
                # Inherited from equiformer_v3_mve.yaml rather than copied; a
                # value that drifts would only surface as a shape mismatch when
                # the checkpoint reaches the GOLF stage.
                base = compose(config_name="train_baseline_equiformer_v3_mve",
                               overrides=overrides)
                shared = {
                    k: v for k, v in base.model.items()
                    if k not in ("regress_stress", "direct_prediction")
                }
                for key, value in shared.items():
                    assert cfg.model[key] == value, (
                        f"model.{key} drifted from the stress-free config: "
                        f"{cfg.model[key]} != {value}"
                    )
                print(
                    f"PASS  stress loss wired (coef {cfg.trainer.stress_loss_coef:g}), "
                    f"{len(shared)} architecture keys inherited unchanged"
                )

            if config_name.startswith("train_baseline"):
                # train_baseline builds the scheduler with onecycle_* only; a
                # resettable scheduler would assert here.
                sched = cfg.trainer.lr_scheduler._target_
                assert sched == "torch.optim.lr_scheduler.OneCycleLR", sched
                assert cfg.remap is not None
                # NLL is what trains the variance head.
                assert (
                    cfg.trainer.force_loss.loss._target_
                    == "GOLF.models.losses.NLLLossMVE"
                )
                print("PASS  OneCycleLR scheduler + NLLLossMVE force loss")

                # Reproduce GOLFTrainer's optimizer/scheduler construction
                # without DDP (which needs CUDA and a process group), so the
                # actual config values are exercised.
                optimizer = instantiate(cfg.trainer.optimizer)(model.parameters())
                sched_partial = instantiate(cfg.trainer.lr_scheduler)
                assert sched_partial.func is torch.optim.lr_scheduler.OneCycleLR

                # Mirror GOLFTrainer: the horizon is in optimizer steps, so the
                # batch count is divided by grad_accumulation_steps.
                accum = cfg.trainer.grad_accumulation_steps
                assert accum >= 1, accum
                steps_per_epoch, epochs = 100, cfg.max_epochs_num
                total_steps = max(1, -(-(steps_per_epoch * epochs) // accum))
                scheduler = sched_partial(optimizer, total_steps=total_steps)
                start_lr = optimizer.param_groups[0]["lr"]
                seen = [start_lr]
                for _ in range(total_steps - 1):
                    optimizer.step()
                    scheduler.step()
                    seen.append(optimizer.param_groups[0]["lr"])
                peak, end = max(seen), seen[-1]
                assert abs(peak - 5.0e-5) / 5.0e-5 < 0.02, f"peak lr {peak:.2e}"
                assert start_lr < peak and end < peak, (start_lr, peak, end)
                print(
                    f"PASS  OneCycle LR path: {start_lr:.2e} -> {peak:.2e} -> "
                    f"{end:.2e} over {total_steps} optimizer steps "
                    f"({steps_per_epoch * epochs} batches / accum {accum})"
                )

            refs = instantiate(
                {
                    "_target_": "GOLF.data.load_element_references",
                    "path": None,
                    "scale": 1.0,
                }
            )
            assert refs.shape == (119,), tuple(refs.shape)
            print(f"PASS  element references load: {refs.shape[0]} coefficients")

            if config_name == "train_GOLF_equiformer_v3_mve":
                assert (
                    cfg.genuine_oracle._target_ == "GOLF.env.DFTOracle"
                ), cfg.genuine_oracle._target_
                # The oracle must reference VASP energies with the same
                # coefficients the dataset/env use. Both are eV now, so they are
                # the identical tensor with no scaling in between.
                assert (
                    cfg.genuine_oracle.atomrefs._target_
                    == "GOLF.data.load_element_references"
                ), cfg.genuine_oracle.atomrefs
                oracle_refs = instantiate(cfg.genuine_oracle.atomrefs)
                dataset_refs = instantiate(
                    {"_target_": "GOLF.data.load_element_references", "scale": 1.0}
                )
                assert torch.equal(oracle_refs, dataset_refs), (
                    "oracle and dataset element references differ"
                )
                print("PASS  VASP oracle references == dataset references (eV)")
                assert cfg.genuine_oracle.wait_data_timeout > 3600
                # The MVE threshold is dimensional: variance of force magnitude,
                # so (eV/A)^2. The molecular default is 1e-4 (Hartree/A)^2, which
                # is 740x smaller in these units -- the materials path must not
                # inherit it.
                thr = cfg.surrogate_oracle.force_threshold_strategy.threshold
                assert thr > 1e-3, (
                    f"force threshold {thr} looks like the Hartree value; the "
                    "materials config should use mve_oracle_materials.yaml"
                )
                assert (
                    cfg.surrogate_oracle._target_
                    == "GOLF.uncertainty.surrogate_oracles.MVEOracle"
                )
                print("PASS  VASP genuine oracle + MVE surrogate oracle wired")

                env = instantiate(cfg.wrapper.env)
                assert type(env).__name__ == "AseLmdbOptimizationWrapper"
                # Native eV: MPTrj labels and vasp_worker output are both eV.
                assert env.energy_scale == 1.0 and env.force_scale == 1.0, (
                    f"energy_scale={env.energy_scale}, force_scale={env.force_scale}; "
                    "the materials pipeline should not rescale"
                )
                print(f"PASS  env: {type(env).__name__}, native eV (no rescaling)")

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
