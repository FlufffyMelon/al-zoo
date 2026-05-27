import argparse
import os
import pickle
import sys

# Add the parent directory to the Python path if the script is run directly
if __name__ == "__main__":
    # Get the directory of this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Get the parent directory (GOLF)
    parent_dir = os.path.dirname(script_dir)
    # Get the root directory (parent of GOLF)
    root_dir = os.path.dirname(parent_dir)

    # Add the root directory to the Python path
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

import numpy as np
import psi4
from psi4 import SCFConvergenceError

# Import common utilities
from distributed_dft.utils import str_to_bool

PSI4_BOHR2ANGSTROM = 0.52917720859


def xyz2psi4mol(atoms, coordinates):
    molecule_string = HEADER + "\n".join(
        [
            " ".join(
                [
                    atom,
                ]
                + list(map(str, x))
            )
            for atom, x in zip(atoms, coordinates)
        ]
    )
    mol = psi4.geometry(molecule_string)
    return mol


def pyg_data2ase_atoms(pyg_data):
    # Check if input is dictionary or object and access data accordingly
    if isinstance(pyg_data, dict):
        atomic_numbers = [str(atom) for atom in pyg_data["z"]]
        coordinates = pyg_data["pos"]
    else:
        # Legacy support for Data objects
        atomic_numbers = [str(atom) for atom in pyg_data.z.tolist()]
        coordinates = pyg_data.pos.tolist()

    return xyz2psi4mol(atomic_numbers, coordinates)


def get_dft_forces_energy(mol):
    # Energy in Hartrees, force in Hatrees/Angstrom
    try:
        gradient, wfn = psi4.driver.gradient(
            FUNCTIONAL_STRING, **{"molecule": mol, "return_wfn": True}
        )
        energy = wfn.energy()
        forces = -np.array(gradient) / PSI4_BOHR2ANGSTROM
        return energy, forces
    except SCFConvergenceError:
        # Set energy to some threshold if SOSCF does not converge
        return None, None
    finally:
        psi4.core.clean()


def calculate_dft_energy_item(task):
    # Get molecule from the queue
    conformation_id, step, pyg_data = task

    molecule = pyg_data2ase_atoms(pyg_data)
    energy, gradient = get_dft_forces_energy(molecule)

    return conformation_id, step, energy, gradient


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_path", type=str, required=True)
    parser.add_argument("--result_path", type=str, required=True)
    parser.add_argument("--num_threads", type=int, required=True)
    parser.add_argument(
        "--verbose",
        type=str_to_bool,
        default=False,
        help="Enable verbose output (true/false)",
    )
    args = parser.parse_args()

    # Set Psi4 memory and scratch path
    psi4_memory = "8 GB"  # Default memory allocation

    # If environment has PSI4_MEMORY variable, use that instead
    if "PSI4_MEMORY" in os.environ:
        psi4_memory = os.environ["PSI4_MEMORY"]

    psi4.set_memory(psi4_memory)

    # Set scratch path (instance-specific if provided)
    scratch_dir = os.environ.get("PSI4_SCRATCH_DIR", "/dev/shm/")
    os.makedirs(scratch_dir, exist_ok=True)
    psi4.core.IOManager.shared_object().set_default_path(scratch_dir)
    psi4.core.set_output_file("/dev/null")

    # Set constants
    HEADER = "units ang \n nocom \n noreorient \n"
    FUNCTIONAL_STRING = "wb97x-d/def2-svp"

    # Set number of threads per worker
    num_threads = args.num_threads
    psi4.core.set_num_threads(num_threads)

    # Also set environment variables for any other libraries that might use threads
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)

    # Load the task
    with open(args.task_path, "rb") as file_obj:
        task = pickle.load(file_obj)

    # Run the calculation
    result = calculate_dft_energy_item(task)

    # Save the result
    with open(args.result_path, "wb") as file_obj:
        pickle.dump(result, file_obj)
