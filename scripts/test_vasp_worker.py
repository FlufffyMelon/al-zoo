"""Run real VASP through the DFT client path and check the GOLF contract.

Exercises vasp_worker.py both via its CLI (as dft_client invokes it) and via
``dft_client.run_dft_worker`` itself, so everything between the redis loop and
VASP is covered. Redis is not needed.

Intended to run wherever VASP lives -- e.g. inside a container that has the
binary and the PAW potentials:

    docker exec \\
      -e PYTHONPATH=/opt/golf_worker \\
      -e VASP_PP_PATH=/path/containing/potpaw_PBE \\
      -e VASP_BIN=/usr/bin/vasp_std \\
      vasp_subs python3 /opt/golf_worker/scripts/test_vasp_worker.py

VASP_PP_PATH must be the directory *containing* potpaw_PBE, not potpaw_PBE
itself: ASE resolves $VASP_PP_PATH/potpaw_PBE/<element>/POTCAR.

Roughly a minute on 8 cores: two SCF runs on a 2-atom cell plus a failure case.
"""

import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from distributed_dft import vasp_worker  # noqa: E402
from distributed_dft.dft_client import run_dft_worker  # noqa: E402
from distributed_dft.utils import unpack_result  # noqa: E402

WORKER = os.path.abspath(vasp_worker.__file__)
NUM_THREADS = int(os.environ.get("TEST_NUM_THREADS", "8"))
LATTICE = 5.43

# Si diamond, PBE, converged: -10.84 eV for the 2-atom cell.
SI_REFERENCE_PER_ATOM = -5.42

# eV/Angstrom^3 per GPa, for reading stresses at a human scale.
GPA = 1 / 160.21766208

# PBE relaxes Si to a = 5.47 A, so the experimental 5.43 A used here is a
# slightly compressed cell: ~0.7% linear strain against a bulk modulus of
# ~88 GPa, i.e. a couple of GPa of hydrostatic pressure. The band is wide
# because only the order of magnitude and the sign are being tested -- the sign
# says the stress follows ASE's convention (sigma = dE/de / V, negative under
# compression) rather than VASP's opposite one, and the magnitude says it was
# converted out of kBar (VASP's own numbers here are ~19, i.e. 1600x larger).
SI_PRESSURE_GPA_RANGE = (0.2, 8.0)


def si_payload(displace: float = 0.0) -> dict:
    """Silicon in the dict shape DFTOracle.submit_tasks sends.

    The 2-atom diamond primitive cell is FCC, not cubic -- two atoms in a cubic
    a=5.43 cell would be a quarter of the right density.

    submit_tasks does ``{k: v.tolist()}`` over the PyG Data fields, so cell
    arrives as [1, 3, 3] and pbc as [[bool, bool, bool]]; the worker has to cope
    with those leading singleton dims.
    """
    h = LATTICE / 2
    pos = [[0.0, 0.0, 0.0], [LATTICE / 4, LATTICE / 4, LATTICE / 4]]
    pos[1][0] += displace
    return {
        "z": [14, 14],
        "pos": pos,
        "cell": [[[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]],
        "pbc": [[True, True, True]],
        "natoms": [2],
    }


def run_worker_cli(task, tmpdir, tag, timeout=3600):
    """Invoke the worker exactly as dft_client.run_dft_worker does."""
    task_path = os.path.join(tmpdir, f"task_{tag}.pkl")
    result_path = os.path.join(tmpdir, f"result_{tag}.pkl")
    with open(task_path, "wb") as f:
        pickle.dump(task, f)
    open(result_path, "wb").close()

    proc = subprocess.run(
        [
            sys.executable, WORKER,
            "--task_path", task_path,
            "--result_path", result_path,
            "--num_threads", str(NUM_THREADS),
        ],
        capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        return None, proc
    with open(result_path, "rb") as f:
        return pickle.load(f), proc


def main() -> int:
    print(
        f"VASP_BIN={os.environ.get('VASP_BIN', vasp_worker.__dict__.get('VASP_BIN', 'default'))} "
        f"VASP_PP_PATH={os.environ.get('VASP_PP_PATH')} "
        f"kspacing={vasp_worker.VASP_KSPACING} threads={NUM_THREADS}"
    )
    assert "gga" not in vasp_worker.VASP_FLAGS, (
        "VASP_FLAGS sets `gga`; RPBE contradicts the PBE potentials and shifts "
        "Si by 0.5 eV away from the MPTrj level of theory"
    )
    assert vasp_worker.VASP_FLAGS.get("kspacing"), (
        "VASP_FLAGS has no kspacing; ASE would write a 1x1x1 KPOINTS, which is "
        "meaningless for a periodic solid (~17 eV error on bulk Si)"
    )
    print("PASS  flags specify k-point sampling and do not override the functional")

    assert vasp_worker.VASP_FLAGS["isif"] >= 2, (
        "ISIF < 2 makes VASP skip the stress tensor entirely -- OUTCAR then has "
        "no 'in kB' line and every conformation comes back without a label"
    )
    print("PASS  ISIF asks VASP for the stress tensor")

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. CLI contract. Note the absence of --work_path: dft_client passes
        #    only task/result/num_threads, so requiring it made the worker
        #    unusable from the client.
        start = time.time()
        result, proc = run_worker_cli((12345, 0, si_payload()), tmpdir, "si")
        assert result is not None, f"worker failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        assert len(result) == 5, f"expected a 5-tuple, got {len(result)}"
        conf_id, step, energy, forces, stress = result
        assert (conf_id, step) == (12345, 0), (conf_id, step)
        print(f"PASS  CLI contract without --work_path ({time.time() - start:.1f}s)")

        assert energy is not None, "VASP did not converge"
        forces = np.asarray(forces)
        assert forces.shape == (2, 3), f"force shape {forces.shape}"
        assert np.isfinite(energy) and np.isfinite(forces).all()

        # 2. Units and physics. Hartree would be ~-0.2 eV/atom, two orders down.
        per_atom = energy / 2
        assert abs(per_atom - SI_REFERENCE_PER_ATOM) < 0.3, (
            f"{per_atom:.4f} eV/atom vs the {SI_REFERENCE_PER_ATOM} eV/atom "
            "reference for Si PBE -- wrong units, functional or k-mesh?"
        )
        print(f"PASS  bulk Si energy in eV: {energy:.4f} eV ({per_atom:.4f}/atom)")

        fmax = np.abs(forces).max()
        assert fmax < 0.05, f"ideal-lattice forces should vanish, got {fmax:.4f} eV/A"
        print(f"PASS  ideal-lattice forces vanish (max |F| = {fmax:.2e} eV/A)")

        # 2b. Stress: shape, symmetry, units and sign.
        assert stress is not None, (
            "no stress came back; VASP_STRESS off, or OUTCAR carried no 'in kB'"
        )
        stress = np.asarray(stress)
        assert stress.shape == (3, 3), f"stress shape {stress.shape}"
        assert np.isfinite(stress).all()
        asymmetry = np.abs(stress - stress.T).max()
        assert asymmetry < 1e-6, f"stress is not symmetric: {asymmetry:.2e}"

        pressure_gpa = -np.trace(stress) / 3 / GPA
        low, high = SI_PRESSURE_GPA_RANGE
        assert low < pressure_gpa < high, (
            f"{pressure_gpa:.2f} GPa on a cell compressed ~0.7% below the PBE "
            f"lattice constant, expected {low}-{high} GPa. Negative means the "
            "sign convention is VASP's rather than ASE's (which would train the "
            "model backwards); a few thousand means the kBar -> eV/A^3 "
            "conversion was skipped."
        )
        print(
            f"PASS  bulk Si stress in eV/A^3: P = {pressure_gpa:.2f} GPa "
            f"(compressive, sigma_xx = {stress[0][0]:.5f} eV/A^3)"
        )

        # A cubic crystal at its own symmetry has a purely hydrostatic stress.
        deviatoric = np.abs(stress - np.eye(3) * np.trace(stress) / 3).max()
        assert deviatoric < 1e-3, (
            f"ideal diamond Si should be under hydrostatic stress, but the "
            f"deviatoric part is {deviatoric:.2e} eV/A^3"
        )
        print(f"PASS  ideal-lattice stress is hydrostatic ({deviatoric:.2e} eV/A^3)")

        # 3. Displace an atom: energy up, force restoring along -x.
        result2, proc2 = run_worker_cli((777, 3, si_payload(displace=0.3)), tmpdir, "disp")
        assert result2 is not None, proc2.stderr[-2000:]
        _, _, energy2, forces2, stress2 = result2
        forces2 = np.asarray(forces2)
        assert energy2 is not None and energy2 > energy, (energy2, energy)
        assert np.abs(forces2).max() > 10 * max(fmax, 1e-4)
        assert forces2[1][0] < 0, f"restoring force has the wrong sign: {forces2[1]}"
        print(
            f"PASS  displaced cell: dE=+{energy2 - energy:.4f} eV, "
            f"F[1].x={forces2[1][0]:.3f} eV/A (restoring)"
        )

        # Breaking the cubic symmetry has to show up as a deviatoric stress; a
        # stress read from the wrong place (a fixed cell, a cached OUTCAR) would
        # stay hydrostatic.
        stress2 = np.asarray(stress2)
        deviatoric2 = np.abs(stress2 - np.eye(3) * np.trace(stress2) / 3).max()
        assert deviatoric2 > max(10 * deviatoric, 1e-3), (
            f"displacing an atom left the stress hydrostatic: deviatoric part "
            f"{deviatoric2:.2e} vs {deviatoric:.2e} eV/A^3 for the ideal cell"
        )
        print(
            f"PASS  displaced cell breaks the stress symmetry "
            f"({deviatoric2:.2e} eV/A^3 deviatoric)"
        )

        # 4. The integration point the redis loop actually uses.
        client_result = run_dft_worker(
            task=(999, 7, si_payload()),
            num_threads=NUM_THREADS,
            temp_dir=tmpdir,
            timeout_seconds=3600,
            dft_script_path=WORKER,
            client_id=0,
        )
        assert len(client_result) == 5, client_result
        c_id, c_step, c_energy, c_forces, c_stress = client_result
        assert (c_id, c_step) == (999, 7), (c_id, c_step)
        assert c_energy is not None, "run_dft_worker returned no energy"
        assert abs(c_energy - energy) < 1e-3, (
            f"run_dft_worker gave {c_energy}, direct CLI gave {energy}"
        )
        assert np.asarray(c_forces).shape == (2, 3)
        assert np.asarray(c_stress).shape == (3, 3)
        print(
            f"PASS  dft_client.run_dft_worker -> {c_energy:.4f} eV, forces (2, 3), "
            "stress (3, 3)"
        )

        # 5. A structure with no cell must fail loudly, and the client must
        #    degrade to (id, step, None, None) rather than crash the loop.
        bad = (1, 0, {"z": [14], "pos": [[0.0, 0.0, 0.0]], "natoms": [1]})
        bad_cli, _ = run_worker_cli(bad, tmpdir, "nocell", timeout=300)
        assert bad_cli is None, "a cell-less structure should not yield a result"
        bad_client = run_dft_worker(
            task=bad, num_threads=NUM_THREADS, temp_dir=tmpdir,
            timeout_seconds=300, dft_script_path=WORKER, client_id=0,
        )
        # The client never sees a result file here, so it falls back to its own
        # 4-element default -- which is why nothing may unpack a result by arity.
        assert bad_client == (1, 0, None, None), bad_client
        assert unpack_result(bad_client) == (1, 0, None, None, None)
        print("PASS  cell-less structure fails loudly; client returns (id, step, None, None)")

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
