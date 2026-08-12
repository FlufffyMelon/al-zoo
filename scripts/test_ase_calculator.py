"""Check the GOLF MVE ASE calculator, including the path matbench-discovery uses.

Covers a checkpoint round-trip through GOLFTrainer's save format, the
element-reference correction, stress, and an actual ASE cell relaxation with
FrechetCellFilter -- which is what the discovery benchmark drives.

    python scripts/test_ase_calculator.py
"""

import os
import sys
import tempfile

import numpy as np
import torch
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GOLF.data.element_references import load_element_references  # noqa: E402
from GOLF.models import EquiformerV3MVE  # noqa: E402
from GOLF.utils.ase_calculator import (  # noqa: E402
    GOLFMVECalculator,
    load_mve_model,
)

MODEL_KWARGS = dict(
    use_pbc=True,
    use_pbc_single=True,
    otf_graph=True,
    regress_forces=True,
    direct_prediction=False,
    max_neighbors=20,
    max_radius=5.0,
    num_radial_basis=8,
    num_layers=2,
    num_channels=32,
    attn_hidden_channels=16,
    num_heads=4,
    attn_alpha_channels=16,
    attn_value_channels=8,
    ffn_hidden_channels=32,
    lmax=2,
    mmax=2,
    attn_grid_resolution_list=[10, 6],
    ffn_grid_resolution_list=[10, 10],
    edge_channels=32,
    gradient_checkpointing_block_list=[0, 0],
    avg_num_nodes=1,
    return_energy_variance=False,
    return_force_variance=True,
)

A = 5.43


def silicon():
    h = A / 2
    return Atoms(
        "Si2",
        cell=[[0, h, h], [h, 0, h], [h, h, 0]],
        positions=[[0, 0, 0], [A / 4 + 0.05, A / 4, A / 4]],
        pbc=True,
    )


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    torch.manual_seed(0)
    model = EquiformerV3MVE(**{**MODEL_KWARGS, "regress_stress": False}).to(device)

    # 1. Energy/forces, and the variance the MVE head exists for.
    calc = GOLFMVECalculator(model=model, device=device, element_references=None)
    atoms = silicon()
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    assert np.isfinite(energy), energy
    assert forces.shape == (2, 3), forces.shape
    assert "forces_variance" in calc.results and calc.results["forces_variance"].shape == (2,)
    assert calc.results["max_forces_variance"] > 0
    print(
        f"PASS  energy/forces/variance: E={energy:.4f} eV, |F|max={np.abs(forces).max():.4f}, "
        f"max var={calc.results['max_forces_variance']:.3e}"
    )

    # 2. Element references must be added back, or the energy is not comparable
    #    with a DFT total energy.
    refs = load_element_references(None)
    calc_ref = GOLFMVECalculator(model=model, device=device, element_references=True)
    atoms2 = silicon()
    atoms2.calc = calc_ref
    energy_ref = atoms2.get_potential_energy()
    expected_shift = 2 * float(refs[14])
    assert abs((energy_ref - energy) - expected_shift) < 1e-3, (
        f"reference correction was {energy_ref - energy:.4f}, expected {expected_shift:.4f}"
    )
    print(f"PASS  element references added back (+{energy_ref - energy:.4f} eV for Si2)")

    # 3. A stress-free model must not advertise stress: ASE checks
    #    implemented_properties up front, so a cell relaxation fails immediately
    #    rather than midway through 500 optimizer steps.
    from ase.calculators.calculator import PropertyNotImplementedError

    assert "stress" not in calc.implemented_properties
    try:
        atoms.get_stress()
        raise AssertionError("a regress_stress=False model reported a stress")
    except PropertyNotImplementedError:
        pass
    print("PASS  regress_stress=False does not advertise stress (cell relax fails fast)")

    # 4. With stress on, the full discovery path works: FrechetCellFilter + FIRE.
    torch.manual_seed(0)
    stress_model = EquiformerV3MVE(
        **{**MODEL_KWARGS, "regress_stress": True}
    ).to(device)
    stress_calc = GOLFMVECalculator(model=stress_model, device=device)
    assert "stress" in stress_calc.implemented_properties

    atoms3 = silicon()
    atoms3.calc = stress_calc
    # Recorded before the relaxation below moves atoms3, so the checkpoint
    # round-trip in step 5 compares the same structure.
    reference_energy = atoms3.get_potential_energy()
    stress = atoms3.get_stress()
    assert stress.shape == (6,), stress.shape
    assert np.isfinite(stress).all()
    print(f"PASS  stress is Voigt-6 and finite: {np.array2string(stress, precision=4)}")

    cell_before = atoms3.get_cell().array.copy()
    opt = FIRE(FrechetCellFilter(atoms3), logfile="/dev/null")
    opt.run(fmax=0.05, steps=5)
    cell_after = atoms3.get_cell().array
    assert np.isfinite(atoms3.get_potential_energy())
    assert not np.allclose(cell_before, cell_after), (
        "the cell did not move, so the stress was not driving the relaxation"
    )
    print(
        f"PASS  FrechetCellFilter + FIRE relaxes the cell "
        f"(volume {np.linalg.det(cell_before):.2f} -> {np.linalg.det(cell_after):.2f} A^3)"
    )

    # 5. Checkpoint round-trip in GOLFTrainer's save format: an actor state_dict
    #    whose keys carry the `nnp.` prefix.
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "light_cp_nnp")
        torch.save({f"nnp.{k}": v for k, v in stress_model.state_dict().items()}, ckpt)

        torch.manual_seed(1234)  # different init, so loading must do the work
        fresh = EquiformerV3MVE(**{**MODEL_KWARGS, "regress_stress": True})
        loaded = load_mve_model(fresh, ckpt, device=device)
        reloaded_calc = GOLFMVECalculator(model=loaded, device=device)
        atoms4 = silicon()
        atoms4.calc = reloaded_calc
        reloaded_energy = atoms4.get_potential_energy()
        assert abs(reloaded_energy - reference_energy) < 1e-4, (
            f"reloaded checkpoint gives {reloaded_energy:.6f} eV, original gave "
            f"{reference_energy:.6f} eV on the same structure"
        )
    print("PASS  GOLF `_nnp` checkpoint round-trips through load_mve_model")

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
