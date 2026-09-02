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
#
# It has to point at the PAW set MP actually ran, which is the original PBE
# release (VASP 5.2 era). The later distributions reissue some potentials under
# an unchanged TITEL -- Ni_pv is dated 06Sep2000 in both but the files differ --
# and the total energy moves with them: 266 meV/atom on FeNi3, measured with
# every other input byte-identical. Nothing in the output says which set was
# used, so this is silent. `potpaw_new` on the workers is the PBE set;
# `potpaw_PBE` is PBE_54/64 and must not be used. See check_potcar_set below.
VASP_POTENTIALS_DIR = os.environ.get("VASP_PP_PATH", "/home/workspace/vasp_pp_mp")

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

# MP's k-point density, in k-points per unit reciprocal volume per atom. Used to
# build the mesh the same way MPRelaxSet does; set VASP_MP_KPOINTS=0 to fall back
# to the KSPACING approximation above.
MP_RECIPROCAL_DENSITY = int(os.environ.get("VASP_RECIPROCAL_DENSITY", "64"))

# MP uses ISMEAR=-5 (tetrahedron). It is used here too wherever the mesh is big
# enough for it -- tetrahedron needs a handful of k-points and fails outright on
# a nearly-Gamma-only mesh, which is what large cells get. Setting VASP_ISMEAR
# pins a value instead and switches this off. Worth 27 meV/atom on the carbon
# cell measured here, under 1 meV/atom on FeNi3 and CSc, so it is system
# dependent rather than uniformly negligible.
VASP_ISMEAR_ENV = os.environ.get("VASP_ISMEAR")
MIN_KPOINTS_FOR_TETRAHEDRON = 8
VASP_MP_KPOINTS = str(os.environ.get("VASP_MP_KPOINTS", "1")).lower() not in (
    "0",
    "false",
    "no",
)

# Spin polarisation. MP runs ISPIN=2 with initial moments, so MPTrj labels are
# spin-polarised; computing at ISPIN=1 does not merely converge differently, it
# answers a different question. Measured on structures from this dataset:
# HfMg6Mn came out 1.18 eV lower at ISPIN=2 (0.15 eV/atom) with max force 0.061
# vs 0.394 eV/A -- a six-fold difference in the quantity being learned.
# Set VASP_ISPIN=1 to go back to non-polarised.
VASP_ISPIN = int(os.environ.get("VASP_ISPIN", "2"))

# MP's initial moments, straight from MPRelaxSet's MAGMOM table: only these
# elements start high, everything else starts at 0.6. Note Co, which starts
# *low* despite being a transition metal, and the lanthanides Ce and Eu, which
# start high despite not being one -- a "5 on every transition metal" rule gets
# both wrong.
#
# The table's ionic entries (Ce3+, Mn4+, ...) are omitted: they apply to
# structures carrying oxidation states, and conformations arrive here as bare
# atomic numbers and positions.
MP_INITIAL_MAGMOMS = {
    "Ce": 5.0,
    "Co": 0.6,
    "Cr": 5.0,
    "Eu": 10.0,
    "Fe": 5.0,
    "Mn": 5.0,
    "Mo": 5.0,
    "Ni": 5.0,
    "V": 5.0,
    "W": 5.0,
}
MP_DEFAULT_MAGMOM = 0.6

# PAW potential per element, exactly MPRelaxSet's POTCAR table. Only the
# elements whose choice is not the plain <symbol> POTCAR are listed; MP uses the
# plain one for the rest, which is also what ASE falls back to.
#
# This is the single largest lever on how comparable an energy is with MPTrj.
# Two POTCARs for the same element (Fe vs Fe_pv, say) differ in how many
# electrons are treated as valence, so they define different total energies --
# the numbers are not on the same scale and no amount of convergence brings them
# together. ASE's default, "minimal", deliberately picks the *fewest*-electron
# potential, i.e. the opposite of MP's choice, for 41 elements.
MP_POTCARS = {
    "Ba": "Ba_sv",
    "Be": "Be_sv",
    "Ca": "Ca_sv",
    "Cr": "Cr_pv",
    "Cs": "Cs_sv",
    "Cu": "Cu_pv",
    "Dy": "Dy_3",
    "Er": "Er_3",
    "Fe": "Fe_pv",
    "Ga": "Ga_d",
    "Ge": "Ge_d",
    "Hf": "Hf_pv",
    "Ho": "Ho_3",
    "In": "In_d",
    "K": "K_sv",
    "Li": "Li_sv",
    "Lu": "Lu_3",
    "Mg": "Mg_pv",
    "Mn": "Mn_pv",
    "Mo": "Mo_pv",
    "Na": "Na_pv",
    "Nb": "Nb_pv",
    "Nd": "Nd_3",
    "Ni": "Ni_pv",
    "Os": "Os_pv",
    "Pb": "Pb_d",
    "Pm": "Pm_3",
    "Pr": "Pr_3",
    "Rb": "Rb_sv",
    "Re": "Re_pv",
    "Rh": "Rh_pv",
    "Ru": "Ru_pv",
    "Sc": "Sc_sv",
    "Sm": "Sm_3",
    "Sn": "Sn_d",
    "Sr": "Sr_sv",
    "Ta": "Ta_pv",
    "Tb": "Tb_3",
    "Tc": "Tc_pv",
    "Ti": "Ti_pv",
    "Tl": "Tl_d",
    "V": "V_pv",
    "W": "W_pv",
    "Y": "Y_sv",
    "Yb": "Yb_2",
    "Zr": "Zr_sv",
}

# Where the installed set keeps MP's version of a potential under a different
# directory name. potpaw_new ships a reissued Mg_pv (13Apr2007) and keeps MP's
# own (06Sep2000) alongside it as Mg_pv.old; without this the Mg3Mo cell sits
# 67 meV/atom off its MPTrj label while everything with an unreissued potential
# lands within a few. Keyed by element so MP_POTCARS stays a faithful copy of
# MP's table rather than a mix of table and local packaging.
POTCAR_DIR_OVERRIDES = {"Mg": "Mg_pv.old"}

# ASE takes suffixes, not POTCAR names, and appends them to the symbol. "base"
# supplies a fallback for the handful of elements MP does not pin (Fr, Ra),
# where the plain POTCAR is a poor choice.
MP_SETUPS = {"base": "minimal"}
MP_SETUPS.update(
    {symbol: potcar[len(symbol) :] for symbol, potcar in MP_POTCARS.items()}
)
MP_SETUPS.update(
    {symbol: potcar[len(symbol) :] for symbol, potcar in POTCAR_DIR_OVERRIDES.items()}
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

VASP_LDAU = str(os.environ.get("VASP_LDAU", "1")).lower() not in ("0", "false", "no")

# Stress. MPTrj carries a per-frame stress and EquiformerV3 has a head for it,
# so the oracle returns one too: without it the active-learning loop can only
# fine-tune energy and forces, and the stress head drifts with the trunk it is
# attached to (measured during pretraining: with no stress term the stress MAE
# *grows* while energy improves).
#
# ISIF is what decides whether VASP computes the stress tensor at all. 0 -- the
# setting used until now -- skips it, and OUTCAR then carries no "in kB" line to
# read; 2 computes it. Neither relaxes anything here, because IBRION=-1 and
# NSW=0 keep the run static, so the energy and forces are the same numbers
# either way; the cost is one stress evaluation after the SCF converges. MP's
# own relaxations ran ISIF=3, which computes the same stress and additionally
# moves the cell, so the labels MPTrj stores are comparable with these.
#
# VASP_STRESS=0 goes back to the stress-free ISIF=0 run.
VASP_STRESS = str(os.environ.get("VASP_STRESS", "1")).lower() not in (
    "0",
    "false",
    "no",
)


# Potentials in `potpaw_new` that pymatgen's content fingerprint does not place
# in any known VASP release, i.e. they are not the files MP ran even though the
# other 90 are. Cells containing these still disagree with MPTrj labels by tens
# of meV/atom (measured: Ge4Sc2 +68, Ce2MnN3 -35, AcAu2Eu -19) where everything
# else now lands inside a few. Mg_pv was on this list until POTCAR_DIR_OVERRIDES
# picked up the `.old` copy; the rest have no such copy installed, so closing
# them needs the original PBE release. Re-audit with
# scratchpad/audit_potcars.py after any change to the installed potentials.
UNVERIFIED_POTCARS = frozenset(
    {"Ce", "Eu", "Gd", "Ge_d", "Li_sv", "Na_pv", "Pd", "Sm_3", "Tm"}
)


def check_potcar_set(pp_path: str = None):
    """Complain if the installed PAW set is not the one MP ran.

    Returns None when it looks right, else a message. Getting this wrong costs
    266 meV/atom on FeNi3 and nothing in the VASP output reveals it, so it is
    worth a cheap check on every task: the two releases are told apart by
    Fe_pv's date (06Sep2000 in MP's set, 02Aug2007 in PBE_54/64) and by W_pv,
    which the later releases dropped in favour of W_sv.
    """
    root = os.path.join(pp_path or VASP_POTENTIALS_DIR, "potpaw_PBE")
    if not os.path.isdir(root):
        return f"no potpaw_PBE under {pp_path or VASP_POTENTIALS_DIR}"

    fe_pv = os.path.join(root, "Fe_pv", "POTCAR")
    try:
        with open(fe_pv, "r", errors="ignore") as handle:
            titel = handle.readline().strip()
    except OSError:
        return f"cannot read {fe_pv}"

    if "06Sep2000" in titel and os.path.isdir(os.path.join(root, "W_pv")):
        return None
    return (
        f"{root} is not the PAW set MP used: Fe_pv reads '{titel}' and W_pv is "
        f"{'present' if os.path.isdir(os.path.join(root, 'W_pv')) else 'missing'}. "
        "Expected 'PAW_PBE Fe_pv 06Sep2000' with W_pv (the original PBE release). "
        "Energies from the later releases are not comparable with MPTrj labels "
        "-- 266 meV/atom on FeNi3."
    )


def mp_lmaxmix(atoms) -> dict:
    """LMAXMIX, by MP's own rule.

    LMAXMIX caps the angular momentum carried through charge-density mixing, and
    too low a value changes the converged energy, not just the path to it.

    MP decides it from atomic number alone -- above 56 gets 6, above 20 gets 4 --
    rather than from the actual block. The proxy is coarse (it hands 6 to every
    5d element, Hf through Hg, which have no f valence electrons), but
    reproducing MP means reproducing the rule it used, not a better one.

    Applied to every structure, not only the +U ones: MP sets it unconditionally.
    """
    numbers = atoms.get_atomic_numbers()
    if (numbers > 56).any():
        return {"lmaxmix": 6}
    if (numbers > 20).any():
        return {"lmaxmix": 4}
    return {}


def mp_kpoint_mesh(atoms, reciprocal_density: int = MP_RECIPROCAL_DENSITY):
    """The k-mesh MPRelaxSet would write, as ``(divisions, gamma_centred)``.

    MP specifies k-points as ``reciprocal_density=64`` and lets pymatgen's
    ``Kpoints.automatic_density_by_vol`` turn that into a mesh; a KSPACING value
    only approximates it, and the approximation is not free -- on the carbon and
    aluminium cells measured here it was worth 61 and 23 meV/atom against the
    MPTrj label, which is the same size as everything else fixed in this file.

    This reproduces pymatgen's arithmetic exactly. pymatgen picks Gamma for
    hexagonal, face-centred, or any-odd meshes and Monkhorst otherwise; its
    face-centred test runs a spacegroup analysis, which is replaced here by the
    lattice signature of the primitive face-centred cell (a=b=c, all angles 60),
    the form MP stores fcc and diamond cells in. Depending on spglib being
    importable instead would make the mesh differ between worker hosts.

    Checked against ``MPRelaxSet(...).kpoints`` for the 25 MPTrj cells used to
    validate this file: all 25 agree in both divisions and centring. A
    face-centred cell presented in some other setting, with an all-even mesh,
    would still come out Monkhorst where MP used Gamma.
    """
    lengths = atoms.cell.lengths()
    natoms = len(atoms)
    # pymatgen's reciprocal lattice carries the 2*pi, so its volume is
    # (2*pi)^3 / V. kppa is then a k-point *count* target.
    recip_volume = (2.0 * np.pi) ** 3 / atoms.get_volume()
    kppa = reciprocal_density * recip_volume * natoms
    # pymatgen nudges kppa off a perfect cube, where the mesh would be unstable
    # against rounding.
    if abs(np.floor(kppa ** (1 / 3) + 0.5) ** 3 - kppa) < 1:
        kppa += kppa * 0.01

    ngrid = kppa / natoms
    mult = (ngrid * lengths[0] * lengths[1] * lengths[2]) ** (1 / 3)
    divisions = [int(np.floor(max(mult / length, 1))) for length in lengths]

    a, b, c = lengths
    angles = atoms.cell.angles()
    is_hexagonal = (
        (abs(a - b) < 0.01 and abs(angles[2] - 120) < 5 and abs(angles[0] - 90) < 5
         and abs(angles[1] - 90) < 5)
        or (abs(b - c) < 0.01 and abs(angles[0] - 120) < 5 and abs(angles[1] - 90) < 5
            and abs(angles[2] - 90) < 5)
        or (abs(a - c) < 0.01 and abs(angles[1] - 120) < 5 and abs(angles[0] - 90) < 5
            and abs(angles[2] - 90) < 5)
    )
    is_face_centred = (
        abs(a - b) < 0.01
        and abs(b - c) < 0.01
        and all(abs(angle - 60.0) < 5 for angle in angles)
    )
    has_odd = any(d % 2 == 1 for d in divisions)
    return divisions, bool(has_odd or is_hexagonal or is_face_centred)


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

    settings = {}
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
    """MP's starting moments, per atom.

    The starting guess matters: without one, a spin-polarised run tends to
    collapse to the non-magnetic solution and reproduces the ISPIN=1 answer. It
    also matters *which* guess, since the SCF settles into whichever magnetic
    minimum it starts nearest -- so a guess that differs from MP's can converge
    to a different state and hand back an energy that is not comparable.
    """
    return [
        MP_INITIAL_MAGMOMS.get(symbol, MP_DEFAULT_MAGMOM)
        for symbol in atoms.get_chemical_symbols()
    ]

VASP_FLAGS = {
    "ibrion": -1,
    "nsw": 0,
    # >=2 so VASP computes the stress tensor; see VASP_STRESS above.
    "isif": 2 if VASP_STRESS else 0,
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
    "setups": MP_SETUPS,
    # Aspherical contributions to the PAW one-centre terms. MP sets LASPH=True;
    # VASP defaults to False, and the difference is not a convergence detail but
    # a different energy expression, worth tens of meV/atom on transition-metal
    # and f-electron systems -- exactly the ones MPTrj is full of.
    "lasph": True,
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
    "ismear": int(VASP_ISMEAR_ENV or 0),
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


def read_stress(atoms_calc, conformation_id=None):
    """VASP's stress as a 3x3 array in eV/A^3, or None if it is not there.

    Two conversions stand between OUTCAR and a usable label, and ASE's OUTCAR
    reader does both: VASP prints the stress in kBar and with the opposite sign
    to ASE's convention, so its raw numbers are wrong by ~1600x and by a sign.
    What comes back here is ASE's sigma = (1/V) dE/de in eV/A^3 -- the same
    convention and units as the ``stress`` field AseLmdbDataset reads out of the
    MPTrj aselmdb, and as the model's stress head. Nothing downstream would
    complain about the raw kBar numbers; the trainer would simply fit them.

    ``voigt=False`` for the full 3x3, which flattens to the [., 9] the model
    predicts. Unlike forces this needs no ase-sort permutation: the stress is a
    property of the cell, not of individual atoms.

    Returns None rather than raising when the stress is missing (VASP_STRESS=0,
    an ISIF that skips it, or a truncated OUTCAR): the energy and forces from
    the same run are still valid labels and are worth keeping.
    """
    try:
        stress = atoms_calc.get_stress(voigt=False)
    except Exception as err:  # noqa: BLE001 - absent stress raises several types
        print(
            f"no stress in OUTCAR for conformation {conformation_id}: {err}",
            flush=True,
        )
        return None

    if stress is None:
        # ASE's parser stores None when it finds a malformed "in kB" line.
        print(f"unreadable stress for conformation {conformation_id}", flush=True)
        return None

    stress = np.asarray(stress, dtype=float).reshape(3, 3)
    if not np.isfinite(stress).all():
        print(f"non-finite stress for conformation {conformation_id}", flush=True)
        return None
    return stress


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
    # Per-structure, so these cannot live in the module-level flag dict.
    flags.update(mp_lmaxmix(atoms))
    if VASP_MP_KPOINTS:
        divisions, gamma = mp_kpoint_mesh(atoms)
        # KSPACING and an explicit mesh are mutually exclusive: VASP ignores a
        # KPOINTS file whenever KSPACING is in the INCAR.
        flags.pop("kspacing", None)
        flags.pop("kgamma", None)
        flags["kpts"] = divisions
        flags["gamma"] = gamma
        if VASP_ISMEAR_ENV is None:
            npoints = divisions[0] * divisions[1] * divisions[2]
            if npoints >= MIN_KPOINTS_FOR_TETRAHEDRON:
                flags["ismear"] = -5
    if VASP_ISPIN == 2:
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
            return conformation_id, step, None, None, None
        atoms_calc = read(outcar)
        resort = read_ase_resort(work_path)
    except Exception:
        return conformation_id, step, None, None, None

    # Returned in VASP's native eV, eV/Angstrom and eV/Angstrom^3, which is what
    # the materials pipeline uses end to end (dataset labels, element
    # references, model).
    # NOTE: the psi4 worker (worker.py) returns Hartree, because the molecular
    # pipeline is Hartree throughout. The two clients deliberately differ; the
    # units come from whichever oracle a config selects.
    #
    # force_consistent=True asks ASE for VASP's "free energy TOTEN" rather than
    # "energy(sigma->0)". This is the label MPTrj carries: its build script takes
    # ``ionic_step["e_fr_energy"]`` for every frame, which is exactly TOTEN.
    # The two differ by the smearing entropy term, so they agree for anything
    # with a gap and diverge for metals -- and the difference is one-sided
    # (sigma->0 is the higher number), so returning the wrong one biases the
    # oracle upwards on precisely the metallic conformations.
    energy_ev = atoms_calc.get_potential_energy(force_consistent=True)
    forces_ev_per_ang = atoms_calc.get_forces()
    if resort is not None:
        # Back to the caller's atom order. Energy is order-independent; forces
        # are not. Stress is a cell property and needs no permutation either.
        forces_ev_per_ang = forces_ev_per_ang[resort]
    stress_ev_per_ang3 = (
        read_stress(atoms_calc, conformation_id) if VASP_STRESS else None
    )
    return conformation_id, step, energy_ev, forces_ev_per_ang, stress_ev_per_ang3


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

    complaint = check_potcar_set()
    if complaint:
        print(f"WARNING: {complaint}", flush=True)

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
    result = (task[0], task[1], None, None, None)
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
