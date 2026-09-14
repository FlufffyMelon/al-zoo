"""Check the parity loss balance: the new energy loss, and what the config builds.

`L1PerAtomLoss` is the only new code behind
train_baseline_equiformer_v3_mve_stress_parity.yaml, and both of the ways it can
be wrong are silent -- normalising by the wrong atom count, or broadcasting a
[B, 1] energy against a [B] label into a [B, B] matrix and training on every
cross pair. Neither raises; both just change the objective.

No GPU and no database needed:

    python scripts/test_parity_loss_balance.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GOLF.models.losses import L1AtomwiseLoss, L1PerAtomLoss  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(name)


def test_per_atom_normalisation():
    """|dE| / natoms, with the atom counts taken from the batch index."""
    # three systems of 2, 3 and 5 atoms
    batch = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2, 2])
    pred = torch.tensor([1.0, 2.0, 3.0])
    target = torch.tensor([0.0, 0.0, 0.0])
    got = L1PerAtomLoss()(pred, target, batch)
    want = torch.tensor([1.0 / 2, 2.0 / 3, 3.0 / 5])
    check("per-atom normalisation", torch.allclose(got, want), f"{got} != {want}")


def test_shape_robustness():
    """[B, 1] against [B] must not broadcast into [B, B]."""
    batch = torch.tensor([0, 0, 1, 1])
    target = torch.tensor([1.0, 1.0])
    for pred in (torch.tensor([[2.0], [3.0]]), torch.tensor([2.0, 3.0])):
        got = L1PerAtomLoss()(pred, target, batch)
        check(f"shape {tuple(pred.shape)} -> [B]", got.shape == (2,), f"got {tuple(got.shape)}")
        check(f"shape {tuple(pred.shape)} value", torch.allclose(got, torch.tensor([0.5, 1.0])), f"{got}")


def test_size_invariance():
    """A given eV/atom error scores the same whatever the cell size.

    The property MSE on a total energy does not have, and the reason upstream
    uses per_atom_mae: otherwise the largest cells in a batch own the gradient.
    """
    small = L1PerAtomLoss()(torch.tensor([0.4]), torch.tensor([0.0]),
                            torch.zeros(4, dtype=torch.long))
    large = L1PerAtomLoss()(torch.tensor([4.0]), torch.tensor([0.0]),
                            torch.zeros(40, dtype=torch.long))
    check("size invariance (0.1 eV/atom both ways)",
          torch.allclose(small, large), f"{small} vs {large}")


def test_stress_mae_shape():
    """The stress loss reduces [B, 9] to one MAE per system."""
    pred = torch.zeros(3, 9)
    target = torch.full((3, 9), 0.02)
    got = L1AtomwiseLoss()(pred, target, None)
    check("stress mae -> [B]", got.shape == (3,), f"got {tuple(got.shape)}")
    check("stress mae value", torch.allclose(got, torch.full((3,), 0.02)), f"{got}")


def test_config_builds():
    """The config composes to the intended losses and coefficients."""
    try:
        from hydra import compose, initialize_config_dir
        from hydra.core.hydra_config import HydraConfig
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
    except ImportError:
        print("  skip config composition (hydra not importable)")
        return

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not OmegaConf.has_resolver("to_int"):
        OmegaConf.register_new_resolver("to_int", lambda x: int(x))
    with initialize_config_dir(config_dir=os.path.join(repo, "configs"), version_base="1.2"):
        cfg = compose(config_name="train_baseline_equiformer_v3_mve_stress_parity",
                      overrides=["db_path=/tmp/x", "eval_db_path=/tmp/x"],
                      return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        tr = OmegaConf.to_container(cfg.trainer, resolve=True)

    check("energy loss is per-atom L1",
          instantiate(OmegaConf.create(tr["energy_loss"])).loss.__class__.__name__ == "L1PerAtomLoss")
    check("stress loss is MAE",
          instantiate(OmegaConf.create(tr["stress_loss"])).loss.__class__.__name__ == "L1AtomwiseLoss")
    check("stress coefficient is upstream's 5", tr["stress_loss_coef"] == 5.0,
          f"got {tr['stress_loss_coef']}")
    # 6.0 is the measured gradient-parity value; see check_force_energy_parity.py.
    check("force coefficient is the measured parity value", tr["force_loss_coef"] == 6.0,
          f"got {tr['force_loss_coef']}")
    check("clip_value raised above the measured per-batch norm", tr["clip_value"] >= 1000,
          f"got {tr['clip_value']}")


def main():
    print("parity loss balance")
    test_per_atom_normalisation()
    test_shape_robustness()
    test_size_invariance()
    test_stress_mae_shape()
    test_config_builds()
    print("\n%s" % ("all checks passed" if not FAILURES else f"FAILED: {FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
