import logging
import re
import warnings

import numpy as np
import openmm
from openmm import unit as omm_unit
from openff.toolkit import ForceField, Molecule, Topology
from openff.units import unit

# Suppress verbose OpenFF logging
logging.getLogger("openff").setLevel(logging.WARNING)
logging.getLogger("openff.toolkit").setLevel(logging.WARNING)
logging.getLogger("openff.interchange").setLevel(logging.WARNING)


# Unit conversion: 1 eV = 96.4853 kJ/mol
KJ_MOL_TO_EV = 1.0 / 96.4853
KJ_MOL_NM_TO_EV_ANG = KJ_MOL_TO_EV * 0.1  # 1 nm = 10 Å

# Elements supported by OpenFF 2.0.0 (Sage)
OPENFF_SUPPORTED_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}

# Cache for ForceField objects (expensive to create)
_forcefield_cache = {}

# Cache for OpenMM contexts per SMILES (the expensive part to create)
# Structure: {(smiles, forcefield_name, platform): (context, integrator, n_atoms)}
_context_cache = {}
_MAX_CACHE_SIZE = 100  # Limit cache size to prevent memory issues


class UnsupportedElementError(Exception):
    """Raised when a molecule contains elements not supported by OpenFF."""

    pass


def get_forcefield(name="openff-2.0.0.offxml"):
    if name not in _forcefield_cache:
        _forcefield_cache[name] = ForceField(name)
    return _forcefield_cache[name]


def has_atom_mapping(smiles):
    return bool(re.search(r":\d+\]", smiles))


def check_supported_elements(smiles):
    elements = set(re.findall(r"\[([A-Z][a-z]?)", smiles))
    unsupported = elements - OPENFF_SUPPORTED_ELEMENTS
    if unsupported:
        raise UnsupportedElementError(f"Unsupported elements: {unsupported}")


def build_molecule_with_charges(smiles):
    """Build an OpenFF Molecule with partial charges (cached operation).

    This only needs to be done once per SMILES since topology and charges
    don't change during geometry optimization.
    """
    check_supported_elements(smiles)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        if has_atom_mapping(smiles):
            mol = Molecule.from_mapped_smiles(smiles, allow_undefined_stereo=True)
        else:
            mol = Molecule.from_smiles(smiles, allow_undefined_stereo=True)

    mol.assign_partial_charges(partial_charge_method="gasteiger")
    return mol


def get_box_vectors(cell=None):
    default = unit.Quantity(np.eye(3) * 4.0, unit.nanometer)
    if cell is None:
        return default
    cell_np = np.asarray(cell, dtype=np.float64)
    if cell_np.shape != (3, 3) or np.allclose(cell_np, 0.0):
        return default
    return unit.Quantity(cell_np, unit.angstrom)


def _get_or_create_context(smiles, forcefield_name, platform, cell=None):
    """Get cached OpenMM context or create a new one.

    The context, system, and integrator are expensive to create but can be
    reused when only positions change (which is the case during optimization).
    """
    cache_key = (smiles, forcefield_name, platform)

    if cache_key in _context_cache:
        return _context_cache[cache_key]

    # Evict oldest entries if cache is full
    if len(_context_cache) >= _MAX_CACHE_SIZE:
        # Remove first 10% of entries
        keys_to_remove = list(_context_cache.keys())[: _MAX_CACHE_SIZE // 10]
        for key in keys_to_remove:
            ctx, integ, _ = _context_cache.pop(key)
            del ctx
            del integ

    # Build molecule with charges (expensive - involves charge calculation)
    mol = build_molecule_with_charges(smiles)
    n_atoms = mol.n_atoms

    # Add a dummy conformer (positions will be set later)
    dummy_coords = np.zeros((n_atoms, 3), dtype=np.float64)
    mol._conformers = []
    mol.add_conformer(unit.Quantity(dummy_coords, unit.angstrom))

    # Create topology and system (expensive - involves parametrization)
    forcefield = get_forcefield(forcefield_name)
    topology = Topology.from_molecules([mol])
    topology.box_vectors = get_box_vectors(cell)

    system = forcefield.create_openmm_system(
        topology,
        charge_from_molecules=[mol],
        allow_nonintegral_charges=True,
    )

    # Create integrator and context (expensive)
    integrator = openmm.VerletIntegrator(1.0 * omm_unit.femtoseconds)

    if platform is not None:
        platform_obj = openmm.Platform.getPlatformByName(platform)
        context = openmm.Context(system, integrator, platform_obj)
    else:
        context = openmm.Context(system, integrator)

    _context_cache[cache_key] = (context, integrator, n_atoms)
    return context, integrator, n_atoms


def get_openff_energy_and_forces(
    smiles, positions, forcefield_name="openff-2.0.0.offxml", cell=None, platform=None
):
    """Compute energy (eV) and forces (eV/Å) using OpenFF/OpenMM.

    Uses caching to avoid expensive system/context recreation when only
    positions change (which is the typical case during optimization).
    """
    # Get or create cached context
    context, _, n_atoms = _get_or_create_context(
        smiles, forcefield_name, platform, cell
    )

    # Validate positions
    coords = np.asarray(positions, dtype=np.float64)
    if len(coords) != n_atoms:
        raise ValueError(f"Atom count mismatch: expected {n_atoms}, got {len(coords)}")

    # Convert positions to nanometers and set them (cheap operation)
    positions_nm = coords * 0.1  # Angstrom to nanometer
    context.setPositions(positions_nm * omm_unit.nanometer)

    # Get energy and forces (the actual computation)
    state = context.getState(getEnergy=True, getForces=True)

    # Convert to eV and eV/Å
    energy_kj = state.getPotentialEnergy().value_in_unit(omm_unit.kilojoule_per_mole)
    energy_ev = energy_kj * KJ_MOL_TO_EV

    forces_kj_nm = state.getForces(asNumpy=True).value_in_unit(
        omm_unit.kilojoule_per_mole / omm_unit.nanometer
    )
    forces_ev_ang = forces_kj_nm * KJ_MOL_NM_TO_EV_ANG

    return energy_ev, forces_ev_ang.astype(np.float32)


def clear_context_cache():
    """Clear the context cache to free memory."""
    global _context_cache
    for ctx, integ, _ in _context_cache.values():
        del ctx
        del integ
    _context_cache = {}


# Keep the old function for backward compatibility (non-cached version)
def build_molecule(smiles, positions):
    """Build molecule with positions (legacy function)."""
    mol = build_molecule_with_charges(smiles)
    coords = np.asarray(positions, dtype=np.float64)

    if mol.n_atoms != len(coords):
        raise ValueError(f"Atom count mismatch: {mol.n_atoms} vs {len(coords)}")

    mol._conformers = []
    mol.add_conformer(unit.Quantity(coords, unit.angstrom))
    return mol
