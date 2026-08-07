import argparse
import os
import pickle
import shutil
import sys
import subprocess
import tempfile

import numpy as np
from ase import Atoms
from ase.calculators.vasp import Vasp
from ase.io import read

# Add the parent directory to the Python path if the script is run directly
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pkg_parent = os.path.dirname(script_dir)
    if pkg_parent not in sys.path:
        sys.path.insert(0, pkg_parent)

from distributed_dft.utils import str_to_bool


# ASE resolves POTCARs as $VASP_PP_PATH/potpaw_<XC>/<element>/POTCAR, so this
# must be the directory *containing* potpaw_PBE, not potpaw_PBE itself. The
# previous default pointed one level too deep and no POTCAR would be found.
VASP_POTENTIALS_DIR = os.environ.get("VASP_PP_PATH", "/home/workspace")

# Brillouin-zone sampling density in A^-1. Without it ASE writes a 1x1x1
# KPOINTS, which is meaningless for a periodic solid: on the 2-atom Si
# primitive cell that alone moves the total energy by ~17 eV (+6.56 eV instead
# of -10.84 eV). Match this to whatever produced the training labels.
VASP_KSPACING = float(os.environ.get("VASP_KSPACING", "0.22"))

VASP_FLAGS = {
    "ibrion": -1,
    "nsw": 0,
    "isif": 0,
    "isym": 0,
    "lreal": "Auto",
    "symprec": 1e-10,
    # NOTE: MPTrj/Materials Project labels were produced at ENCUT 520. 900 is
    # far more expensive and, more importantly, not the same level of theory as
    # the training data.
    "encut": 900.0,
    # Force labels drive the GOLF optimizer, so converge tighter than the
    # 1e-3 used for plain energy screening.
    "ediff": 1e-5,
    "nelm": 100,
    "ncore": 2,
    # No "gga" override: it previously said "RP" (RPBE), which contradicts the
    # PBE potentials and xc selected here and shifts Si by 0.53 eV. ASE maps
    # xc="PBE" to GGA=PE on its own.
    "pp": "PBE",
    "xc": "PBE",
    "setups": "minimal",
    "algo": "Normal",
    "prec": "Accurate",
    "kspacing": VASP_KSPACING,
    "kgamma": True,
    # Charge/wavefunction dumps are large and nothing downstream reads them.
    "laechg": False,
    "lwave": False,
    "lcharg": False,
}


def pyg_data2ase_atoms(pyg_data):
    """Rebuild an ASE Atoms from the dict DFTOracle.submit_tasks serialises.

    ``submit_tasks`` sends ``{k: v.tolist()}`` over every tensor field of the PyG
    Data object. ``cell`` is stored as [1, 3, 3] so that PyG batching produces
    [batch_size, 3, 3], so it arrives here with a leading singleton dim; ``pbc``
    likewise arrives as [[bool, bool, bool]].
    """
    if isinstance(pyg_data, dict):
        atomic_numbers = pyg_data["z"]
        coordinates = pyg_data["pos"]
        cell = pyg_data.get("cell")
        pbc = pyg_data.get("pbc")
    else:
        atomic_numbers = pyg_data.z.tolist()
        coordinates = pyg_data.pos.tolist()
        cell = pyg_data.cell.tolist() if hasattr(pyg_data, "cell") else None
        pbc = pyg_data.pbc.tolist() if hasattr(pyg_data, "pbc") else None

    if cell is None:
        raise ValueError(
            "VASP requires a unit cell, but this conformation carries none. "
            "Use a periodic dataset (see GOLF.env.AseLmdbEnv)."
        )

    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    pbc = (
        np.asarray(pbc, dtype=bool).reshape(-1)[:3]
        if pbc is not None
        else np.array([True, True, True])
    )

    return Atoms(numbers=atomic_numbers, positions=coordinates, cell=cell, pbc=pbc)


def run_vasp(work_path, num_threads, task):
    conformation_id, step, pyg_data = task
    calc = Vasp(directory=work_path, **VASP_FLAGS)
    atoms = pyg_data2ase_atoms(pyg_data)
    calc.write_input(atoms)

    vasp_bin = os.environ.get("VASP_BIN", "/tmp/vasp.6.4.0/bin/vasp_std")
    mpi_launcher = os.environ.get("VASP_MPI_LAUNCHER", "mpiexec")
    cmd = [mpi_launcher, "-n", str(num_threads), vasp_bin]

    try:
        with open(os.path.join(work_path, "out.txt"), "w") as out_file:
            subprocess.run(
                cmd,
                cwd=work_path,
                stdout=out_file,
                stderr=subprocess.STDOUT,
                check=True,
            )
        atoms_calc = read(os.path.join(work_path, "OUTCAR"))
    except Exception:
        return conformation_id, step, None, None

    # Returned in VASP's native eV and eV/Angstrom, which is what the materials
    # pipeline uses end to end (dataset labels, element references, model).
    # NOTE: the psi4 worker (worker.py) returns Hartree, because the molecular
    # pipeline is Hartree throughout. The two clients deliberately differ; the
    # units come from whichever oracle a config selects.
    energy_ev = atoms_calc.get_potential_energy()
    forces_ev_per_ang = atoms_calc.get_forces()
    return conformation_id, step, energy_ev, forces_ev_per_ang


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_path", type=str, required=True)
    parser.add_argument("--result_path", type=str, required=True)
    parser.add_argument("--num_threads", type=int, required=True)
    # Optional so this worker is a drop-in for worker.py: dft_client.run_dft_worker
    # only passes --task_path/--result_path/--num_threads.
    parser.add_argument("--work_path", type=str, default=None)
    parser.add_argument(
        "--verbose",
        type=str_to_bool,
        default=False,
        help="Enable verbose output (true/false)",
    )
    args = parser.parse_args()

    num_threads = args.num_threads

    os.environ["VASP_PP_PATH"] = VASP_POTENTIALS_DIR
    os.environ.setdefault("ASE_VASP_COMMAND", "vasp_std")

    with open(args.task_path, "rb") as file_obj:
        task = pickle.load(file_obj)

    # Each VASP run needs a private scratch dir for its INCAR/POSCAR/OUTCAR.
    owns_work_path = args.work_path is None
    work_path = args.work_path or tempfile.mkdtemp(prefix="vasp_run_")
    os.makedirs(work_path, exist_ok=True)

    try:
        result = run_vasp(work_path, num_threads, task)
    finally:
        if owns_work_path:
            shutil.rmtree(work_path, ignore_errors=True)

    with open(args.result_path, "wb") as file_obj:
        pickle.dump(result, file_obj)
