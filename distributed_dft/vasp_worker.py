import argparse
import os
import pickle
import shutil
import signal
import sys
import subprocess
import tempfile
import uuid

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

# Materials Project settings, because MPTrj -- the training data -- came from MP
# relaxations. Labels produced at a different level of theory are not comparable
# with the ones the model was pretrained on.
#
# MP specifies k-points as reciprocal_density=64 rather than a KSPACING; running
# MPRelaxSet over MPTrj cells gives an equivalent KSPACING of 0.28-0.30 A^-1
# (e.g. 5x5x5 for a 4-atom cell, 4x4x2 for an 18-atom one). Without any setting
# ASE writes a 1x1x1 KPOINTS, which is meaningless for a solid: on the 2-atom Si
# primitive cell that alone is worth ~17 eV.
VASP_ENCUT = float(os.environ.get("VASP_ENCUT", "520.0"))
VASP_KSPACING = float(os.environ.get("VASP_KSPACING", "0.30"))

# Spin polarisation. MP runs ISPIN=2 with initial moments, so MPTrj labels are
# spin-polarised; computing at ISPIN=1 does not merely converge differently, it
# answers a different question. Measured on structures from this dataset:
# HfMg6Mn came out 1.18 eV lower at ISPIN=2 (0.15 eV/atom) with max force 0.061
# vs 0.394 eV/A -- a six-fold difference in the quantity being learned.
# Set VASP_ISPIN=1 to go back to non-polarised.
VASP_ISPIN = int(os.environ.get("VASP_ISPIN", "2"))

# MP's initial guess: 5 on transition metals, 0.6 on everything else.
_TRANSITION_METALS = frozenset(
    list(range(21, 31)) + list(range(39, 49)) + list(range(72, 81))
)


# Hubbard U, exactly as MPRelaxSet applies it: only to these transition metals,
# and only when the structure also contains an O or F anion. Values in eV.
MP_LDAU_U = {
    "Co": 3.32,
    "Cr": 3.70,
    "Fe": 5.30,
    "Mn": 3.90,
    "Mo": 4.38,
    "Ni": 6.20,
    "V": 3.25,
    "W": 6.20,
}
MP_LDAU_ANIONS = frozenset({"O", "F"})

# LMAXMIX has to cover the highest angular momentum being mixed, or the charge
# density converges poorly for d/f systems. MP uses 4 for d, 6 for f.
_D_BLOCK = frozenset(
    list(range(21, 31)) + list(range(39, 49)) + list(range(72, 81))
)
_F_BLOCK = frozenset(list(range(57, 72)) + list(range(89, 104)))

VASP_LDAU = str(os.environ.get("VASP_LDAU", "1")).lower() not in ("0", "false", "no")


def mp_ldau_settings(atoms) -> dict:
    """MP's +U for transition-metal oxides and fluorides.

    MPTrj energies for these systems include the Hubbard correction, so an
    oracle without it answers a different question -- by several eV for an
    oxide, far more than the ISPIN difference.

    Returned via ASE's ``ldau_luj`` mapping rather than raw LDAUU/LDAUJ/LDAUL
    arrays: those are positional and must line up with the species order in
    POSCAR/POTCAR, which is exactly the kind of thing that goes wrong silently.
    ASE builds them from the species names itself.
    """
    symbols = set(atoms.get_chemical_symbols())
    numbers = set(atoms.get_atomic_numbers().tolist())

    settings = {}
    if numbers & _F_BLOCK:
        settings["lmaxmix"] = 6
    elif numbers & _D_BLOCK:
        settings["lmaxmix"] = 4

    if not (symbols & MP_LDAU_ANIONS) or not (symbols & set(MP_LDAU_U)):
        return settings

    settings.update(
        ldau=True,
        ldautype=2,
        ldauprint=1,
        ldau_luj={
            s: (
                {"L": 2, "U": MP_LDAU_U[s], "J": 0.0}
                if s in MP_LDAU_U
                # L=-1 means "no on-site term"; with U=0 this matches MP's
                # LDAUL=0 entries in effect.
                else {"L": -1, "U": 0.0, "J": 0.0}
            )
            for s in symbols
        },
    )
    return settings


def initial_magmoms(atoms):
    """MP-style starting moments, per atom.

    The starting guess matters: without one, a spin-polarised run tends to
    collapse to the non-magnetic solution and reproduces the ISPIN=1 answer.
    """
    return [
        5.0 if z in _TRANSITION_METALS else 0.6 for z in atoms.get_atomic_numbers()
    ]

VASP_FLAGS = {
    "ibrion": -1,
    "nsw": 0,
    "isif": 0,
    "isym": 0,
    "lreal": "Auto",
    "symprec": 1e-10,
    "encut": VASP_ENCUT,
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
    # Without ISMEAR/SIGMA, ASE leaves VASP's default (ISMEAR=1, SIGMA=0.2),
    # a poor fit for the arbitrary mix of metals, insulators and f-electron
    # systems in MPTrj. Gaussian smearing is the robust general choice.
    #
    # NOTE: MPRelaxSet itself uses ISMEAR=-5 (tetrahedron). That would be the
    # fully faithful setting, but tetrahedron fails outright when a cell yields
    # fewer than 4 k-points, so it is not safe as a blanket default here. This
    # is a residual difference from the level of theory behind the labels.
    "ismear": int(os.environ.get("VASP_ISMEAR", "0")),
    "sigma": float(os.environ.get("VASP_SIGMA", "0.05")),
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


FAILED_RUN_DIR = os.environ.get("VASP_FAILED_DIR", "/tmp/vasp_failed")
FAILED_RUN_KEEP = int(os.environ.get("VASP_FAILED_KEEP", "40"))
# Text only: CHGCAR/WAVECAR are hundreds of MB and say nothing extra.
_ARTIFACTS = ("INCAR", "POSCAR", "KPOINTS", "OSZICAR", "out.txt")


def save_failure_artifacts(work_path: str, conformation_id, reason: str = "no_energy") -> None:
    """Preserve enough of a failed run to tell why it failed.

    OUTCAR is truncated rather than copied whole: the tail carries the
    termination reason and the convergence banner, the rest is bulk.
    """
    try:
        os.makedirs(FAILED_RUN_DIR, exist_ok=True)
        existing = sorted(
            (os.path.join(FAILED_RUN_DIR, d) for d in os.listdir(FAILED_RUN_DIR)),
            key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0,
        )
        for stale in existing[: max(0, len(existing) - FAILED_RUN_KEEP + 1)]:
            shutil.rmtree(stale, ignore_errors=True)

        dest = os.path.join(
            FAILED_RUN_DIR, f"{conformation_id}_{reason}_{uuid.uuid4().hex[:6]}"
        )
        os.makedirs(dest, exist_ok=True)
        for name in _ARTIFACTS:
            src = os.path.join(work_path, name)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dest, name))
        outcar = os.path.join(work_path, "OUTCAR")
        if os.path.exists(outcar):
            with open(outcar, "r", errors="ignore") as fh:
                tail = fh.readlines()[-400:]
            with open(os.path.join(dest, "OUTCAR.tail"), "w") as fh:
                fh.writelines(tail)
    except Exception as err:  # noqa: BLE001 - diagnostics must never break the run
        print(f"could not save failure artifacts: {err}", flush=True)


def read_ase_resort(work_path: str):
    """Permutation mapping VASP's atom order back to the caller's.

    ASE's Vasp calculator sorts atoms by atomic number when it writes POSCAR and
    records the mapping in ase-sort.dat. Reading OUTCAR directly returns arrays
    in that sorted order, so per-atom quantities have to be permuted back or
    every force ends up on the wrong atom. This is not a rare edge case: 331 of
    400 MPTrj structures are reordered, because their species are grouped but
    not in ascending-Z order.

    Returns None when there is no sort file (nothing was reordered).
    """
    sort_path = os.path.join(work_path, "ase-sort.dat")
    if not os.path.exists(sort_path):
        return None
    # Two columns, "sort resort"; the second maps VASP order -> input order.
    data = np.loadtxt(sort_path, dtype=int, ndmin=2)
    if data.size == 0:
        return None
    return data[:, 1]


def _lift_stack_limit() -> None:
    """Remove the 8 MB stack cap before exec'ing VASP.

    VASP puts large per-rank work arrays on the stack, and on big cells they
    exceed the default 8 MB soft limit -- the process dies with SIGSEGV during
    initialisation, before a single SCF step, which reads as "did not converge"
    everywhere downstream. Measured on a 336-atom H96O144Si96 cell at 48 ranks,
    NCORE=2: segfault at 8 MB, runs fine unlimited.

    Raising NCORE also avoids the crash (fewer band groups means smaller
    per-rank arrays) but only by trading away parallel efficiency; this treats
    the actual cause. The container's hard limit is already unlimited, so
    raising the soft limit needs no privileges.
    """
    try:
        import resource

        resource.setrlimit(
            resource.RLIMIT_STACK,
            (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        )
    except (ImportError, ValueError, OSError):
        # Not fatal: small cells run fine at the default limit.
        pass


def scf_converged(outcar_path: str) -> bool:
    """Did the electronic loop reach EDIFF?

    VASP announces one of two things when it leaves the electronic loop:
    "aborting loop because EDIFF is reached" (converged) or "aborting loop EDIFF
    was not reached (unconverged)". Reading the energy without checking is how
    unconverged numbers get silently used as labels -- hard systems (f-electron
    elements especially) routinely exhaust NELM.
    """
    try:
        with open(outcar_path, "r", errors="ignore") as handle:
            text = handle.read()
    except OSError:
        return False

    if "EDIFF was not reached (unconverged)" in text:
        return False
    return "aborting loop because EDIFF is reached" in text


def run_vasp(work_path, num_threads, task):
    conformation_id, step, pyg_data = task
    atoms = pyg_data2ase_atoms(pyg_data)

    flags = dict(VASP_FLAGS)
    if VASP_ISPIN == 2:
        # Per-structure, so it cannot live in the module-level flag dict.
        flags["ispin"] = 2
        flags["magmom"] = initial_magmoms(atoms)
    if VASP_LDAU:
        flags.update(mp_ldau_settings(atoms))

    calc = Vasp(directory=work_path, **flags)
    calc.write_input(atoms)

    vasp_bin = os.environ.get("VASP_BIN", "/tmp/vasp.6.4.0/bin/vasp_std")
    mpi_launcher = os.environ.get("VASP_MPI_LAUNCHER", "mpiexec")
    cmd = [mpi_launcher, "-n", str(num_threads), vasp_bin]

    try:
        with open(os.path.join(work_path, "out.txt"), "w") as out_file:
            env = os.environ.copy()
            # OpenMP threads get their own stacks, sized by this rather than by
            # RLIMIT_STACK.
            env.setdefault("OMP_STACKSIZE", os.environ.get("VASP_OMP_STACKSIZE", "512m"))
            subprocess.run(
                cmd,
                cwd=work_path,
                stdout=out_file,
                stderr=subprocess.STDOUT,
                check=True,
                env=env,
                preexec_fn=_lift_stack_limit,
            )
        outcar = os.path.join(work_path, "OUTCAR")
        if not scf_converged(outcar):
            # VASP still writes an energy after exhausting NELM. Returning it
            # would put an unconverged number into the replay buffer as ground
            # truth, which is worse than returning nothing: DFTOracle drops
            # None results, but it trusts anything else.
            print(
                f"SCF did not converge for conformation {conformation_id} "
                f"(step={step}); discarding.",
                flush=True,
            )
            return conformation_id, step, None, None
        atoms_calc = read(outcar)
        resort = read_ase_resort(work_path)
    except Exception:
        return conformation_id, step, None, None

    # Returned in VASP's native eV and eV/Angstrom, which is what the materials
    # pipeline uses end to end (dataset labels, element references, model).
    # NOTE: the psi4 worker (worker.py) returns Hartree, because the molecular
    # pipeline is Hartree throughout. The two clients deliberately differ; the
    # units come from whichever oracle a config selects.
    energy_ev = atoms_calc.get_potential_energy()
    forces_ev_per_ang = atoms_calc.get_forces()
    if resort is not None:
        # Back to the caller's atom order. Energy is order-independent; forces
        # are not.
        forces_ev_per_ang = forces_ev_per_ang[resort]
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

    # A timed-out calculation is killed by SIGTERM from the client (see
    # dft_client._kill_process_group), which would otherwise skip the cleanup
    # below and leave nothing to inspect -- exactly the case worth inspecting,
    # since a timeout says the calculation was slow but not why.
    def _on_terminate(signum, frame):  # noqa: ARG001
        if owns_work_path:
            save_failure_artifacts(work_path, task[0], reason="timeout")
            shutil.rmtree(work_path, ignore_errors=True)
        os._exit(143)

    signal.signal(signal.SIGTERM, _on_terminate)

    # Bound before the try: run_vasp can raise before returning (a structure
    # with no cell, or ASE failing to write inputs), and the finally clause
    # reads it.
    result = (task[0], task[1], None, None)
    try:
        result = run_vasp(work_path, num_threads, task)
    finally:
        if owns_work_path:
            # Keep the small text inputs/outputs when a calculation produced no
            # energy. Deleting them means every failure has to be reproduced by
            # hand to learn anything, and a failure that does not reproduce
            # standalone (which happens) cannot be diagnosed at all.
            if result[2] is None:
                save_failure_artifacts(work_path, task[0])
            shutil.rmtree(work_path, ignore_errors=True)

    with open(args.result_path, "wb") as file_obj:
        pickle.dump(result, file_obj)
