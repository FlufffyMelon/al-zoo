#!/usr/bin/env python
"""
Compare forces and energies from RDKit (MMFF), OpenFF/OpenMM, and ground truth from LMDB dataset.

Outputs:
- CSV file with per-molecule metrics
- Console summary with aggregated statistics
"""

from __future__ import annotations

import argparse
import collections
import csv
import logging
from pathlib import Path
from typing import Dict, Iterable, Tuple

import lmdb
import numpy as np
import orjson
import zlib
from tqdm import tqdm

import openmm
from openmm import unit as omm_unit
from openff.toolkit import ForceField, Molecule
from openff.units import unit

from rdkit.Chem import MolFromSmiles, AddHs, Conformer, AllChem
from rdkit.Geometry import Point3D


# Unit conversion using OpenMM units module
# Target units: energy in eV, forces in eV/Å
#
# Physical constants:
# - 1 eV = 96.4853 kJ/mol (from CODATA; 1 eV * Avogadro = 96485.3 J/mol)
# - 1 kcal = 4.184 kJ (thermochemical calorie)
# - 1 nm = 10 Å
#
# Derived conversions:
# - kJ/mol -> eV:     divide by 96.4853
# - kcal/mol -> eV:   divide by 23.0605 (= 96.4853 / 4.184)
# - kJ/mol/nm -> eV/Å: divide by 964.853 (= 96.4853 * 10)
# - kcal/mol/Å -> eV/Å: divide by 23.0605

# Use OpenMM's conversion between kcal and kJ to ensure consistency
KCAL_TO_KJ = (1.0 * omm_unit.kilocalorie).value_in_unit(omm_unit.kilojoule)  # = 4.184

# Fundamental constant: 1 eV in kJ/mol
EV_TO_KJ_MOL = 96.4853  # kJ/mol per eV (from Faraday constant / 1000)

# Energy conversion factors
KJ_MOL_TO_EV = 1.0 / EV_TO_KJ_MOL
KCAL_MOL_TO_EV = KCAL_TO_KJ / EV_TO_KJ_MOL

# Force conversion factors (including length unit conversion: nm -> Å means multiply by 10)
# kJ/mol/nm -> eV/Å: (1/96.4853) * (1/10) = 1/964.853
KJ_MOL_NM_TO_EV_ANG = KJ_MOL_TO_EV * 0.1  # 0.1 because 1 nm = 10 Å

# kcal/mol/Å -> eV/Å: just energy conversion, length already in Å
KCAL_MOL_ANG_TO_EV_ANG = KCAL_MOL_TO_EV


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare forces and energies from RDKit, OpenFF/OpenMM, and ground truth."
    )
    parser.add_argument(
        "--lmdb",
        required=True,
        type=Path,
        help="Path to the LMDB dataset.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("force_comparison_metrics.csv"),
        help="Output CSV file for per-molecule metrics (default: force_comparison_metrics.csv).",
    )
    parser.add_argument(
        "--forcefield",
        default="openff-2.0.0.offxml",
        help="OpenFF OFFXML to load (default: openff-2.0.0.offxml).",
    )
    parser.add_argument(
        "--platform",
        default=None,
        help="Optional OpenMM platform name (CPU, CUDA, OpenCL, Reference).",
    )
    parser.add_argument(
        "--max-entries",
        type=int,
        default=None,
        help="Stop after this many molecules (default: process entire LMDB).",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Display a tqdm progress bar.",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    parser.add_argument(
        "--potentials",
        default="openff",
        choices=["openff", "rdkit", "both"],
        help="Which classical potentials to use: 'openff', 'rdkit', or 'both' (default: openff).",
    )
    return parser.parse_args()


def read_db_length(txn: lmdb.Transaction) -> int | None:
    """Try to read db_length key; return None if not present."""
    encoded = txn.get(b"db_length")
    if encoded is None:
        return None
    try:
        return orjson.loads(zlib.decompress(encoded))
    except Exception:
        return orjson.loads(encoded)


def decode_entry(raw: bytes) -> Dict:
    """Decode an LMDB entry (compressed or uncompressed)."""
    try:
        return orjson.loads(zlib.decompress(raw))
    except zlib.error:
        return orjson.loads(raw)


def iter_entries(env: lmdb.Environment) -> Iterable[Tuple[int, Dict]]:
    """Iterate over entries in the LMDB database.

    Handles two formats:
    1. Databases with db_length key: iterate from 1 to db_length
    2. Databases without db_length: iterate all numeric keys
    """
    with env.begin(write=False) as txn:
        db_length = read_db_length(txn)

        if db_length is not None:
            # Format 1: use db_length
            for idx in range(1, db_length + 1):
                raw = txn.get(str(idx).encode("ascii"))
                if raw is None:
                    logging.warning("Entry %d missing; skipping.", idx)
                    continue
                yield idx, decode_entry(raw)
        else:
            # Format 2: iterate all keys, filter numeric ones
            cursor = txn.cursor()
            for key, value in cursor:
                # Try to parse key as integer (skip metadata keys)
                try:
                    idx = int(key.decode("ascii"))
                except (ValueError, UnicodeDecodeError):
                    continue
                yield idx, decode_entry(value)


def set_coordinates(mol, coordinates):
    """Set coordinates on RDKit molecule conformer."""
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        x, y, z = coordinates[i]
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))


def has_atom_mapping(smiles: str) -> bool:
    """Check if SMILES has atom mapping numbers like [C:1], [O:2], etc."""
    import re

    return bool(re.search(r":\d+\]", smiles))


def get_atom_map_order(mol) -> list:
    """Get the position indices for atoms based on their map numbers.

    For mapped SMILES, positions are typically stored in map-number order (1, 2, 3, ...).
    This returns a list where index i contains the position index for atom i.

    Returns:
        List of position indices, one per atom. If atom has map number N,
        its position is at index N-1 in the positions array.
    """
    map_to_pos = []
    for atom in mol.GetAtoms():
        map_num = atom.GetAtomMapNum()
        if map_num > 0:
            # Map numbers are 1-indexed, positions are 0-indexed
            map_to_pos.append(map_num - 1)
        else:
            # No mapping - use atom index (fallback)
            map_to_pos.append(atom.GetIdx())
    return map_to_pos


def reorder_positions_by_atom_map(mol, positions: np.ndarray) -> np.ndarray:
    """Reorder positions array to match RDKit atom ordering for mapped SMILES.

    Args:
        mol: RDKit molecule with atom map numbers
        positions: Positions in atom-map-number order (pos[0] = atom with map 1)

    Returns:
        Positions reordered to match RDKit's atom ordering
    """
    map_to_pos = get_atom_map_order(mol)
    return positions[map_to_pos]


def reorder_forces_to_atom_map(mol, forces: np.ndarray) -> np.ndarray:
    """Reorder forces from RDKit atom ordering back to atom-map-number ordering.

    Args:
        mol: RDKit molecule with atom map numbers
        forces: Forces in RDKit atom ordering

    Returns:
        Forces reordered to atom-map-number ordering (for comparison with GT)
    """
    map_to_pos = get_atom_map_order(mol)
    # Create inverse mapping
    inverse_order = np.argsort(map_to_pos)
    return forces[inverse_order]


def get_rdkit_energy_forces(
    smiles: str, positions: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Compute energy and forces using RDKit MMFF force field.

    Handles both single molecules and multi-component systems (dimers).
    Properly handles mapped SMILES where positions are in atom-map-number order.

    Returns:
        energy: Energy in eV
        forces: Forces in eV/Å, shape (num_atoms, 3) in same order as input positions
    """
    mol = MolFromSmiles(smiles)
    mol = AddHs(mol)
    num_atoms = mol.GetNumAtoms()

    # Check if SMILES has atom mapping - if so, reorder positions
    is_mapped = has_atom_mapping(smiles)
    if is_mapped:
        reordered_positions = reorder_positions_by_atom_map(mol, positions)
    else:
        reordered_positions = positions

    mol.AddConformer(Conformer(num_atoms))
    set_coordinates(mol, reordered_positions)

    # Try MMFF first
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol)
    if mmff_props is not None:
        ff = AllChem.MMFFGetMoleculeForceField(mol, mmff_props, confId=0)
    else:
        ff = None

    # Fall back to UFF if MMFF fails
    if ff is None:
        ff = AllChem.UFFGetMoleculeForceField(mol, confId=0)
        if ff is None:
            raise RuntimeError(
                "Failed to create force field (MMFF and UFF both failed)"
            )

    ff.Initialize()

    # Energy in kcal/mol -> convert to eV
    energy_kcal = ff.CalcEnergy()
    energy_ev = energy_kcal * KCAL_MOL_TO_EV

    # Gradient in kcal/mol/Å -> forces = -gradient, convert to eV/Å
    grad = np.asarray(ff.CalcGrad(), dtype=np.float64).reshape((num_atoms, 3))
    forces_rdkit_order = -grad * KCAL_MOL_ANG_TO_EV_ANG

    # Reorder forces back to atom-map-number ordering (to match GT)
    if is_mapped:
        forces_ev_ang = reorder_forces_to_atom_map(mol, forces_rdkit_order)
    else:
        forces_ev_ang = forces_rdkit_order

    return energy_ev, forces_ev_ang


class UnsupportedElementError(Exception):
    """Raised when a molecule contains elements not supported by OpenFF."""

    pass


# Elements supported by OpenFF 2.0.0 (Sage)
OPENFF_SUPPORTED_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}


def check_supported_elements(smiles: str) -> None:
    """Check if SMILES contains only elements supported by OpenFF.

    Raises UnsupportedElementError if unsupported elements (e.g., Boron) are found.
    """
    import re

    # Extract elements from bracketed atoms like [C:1], [B-:25], [Fe+2]
    elements = set(re.findall(r"\[([A-Z][a-z]?)", smiles))
    unsupported = elements - OPENFF_SUPPORTED_ELEMENTS
    if unsupported:
        raise UnsupportedElementError(f"Unsupported elements: {unsupported}")


def build_openff_molecule(smiles: str, positions: np.ndarray) -> Molecule:
    """Build OpenFF Molecule with conformer from SMILES and positions.

    Handles both mapped SMILES (with atom numbers like [C:1]) and regular SMILES,
    including multi-component systems (dimers with '.' separator).

    Args:
        smiles: SMILES string (mapped or unmapped)
        positions: Atomic positions in Angstroms, shape (n_atoms, 3)

    Returns:
        OpenFF Molecule with conformer and gasteiger charges assigned.

    Raises:
        UnsupportedElementError: If molecule contains unsupported elements.
        ValueError: If atom count doesn't match positions.
    """
    import warnings

    check_supported_elements(smiles)
    coords = np.asarray(positions, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        if has_atom_mapping(smiles):
            mol = Molecule.from_mapped_smiles(smiles, allow_undefined_stereo=True)
        else:
            mol = Molecule.from_smiles(smiles, allow_undefined_stereo=True)

    if mol.n_atoms != len(coords):
        raise ValueError(
            f"Atom count mismatch: {mol.n_atoms} vs {len(coords)} positions"
        )

    mol._conformers = []
    mol.add_conformer(unit.Quantity(coords, unit.angstrom))
    mol.assign_partial_charges(partial_charge_method="gasteiger")

    return mol


def get_box_vectors(cell: list[list[float]] | None) -> unit.Quantity:
    default_box = unit.Quantity(np.eye(3) * 4.0, unit.nanometer)
    if cell is None:
        return default_box
    cell_np = np.asarray(cell, dtype=np.float64)
    if cell_np.shape != (3, 3) or np.allclose(cell_np, 0.0):
        return default_box
    return unit.Quantity(cell_np, unit.angstrom)


def get_openff_energy_forces(
    smiles: str,
    positions: np.ndarray,
    cell: list | None,
    forcefield: ForceField,
    platform: openmm.Platform | None = None,
) -> Tuple[float, np.ndarray]:
    """Compute energy and forces using OpenFF/OpenMM.

    Args:
        smiles: SMILES string (mapped or unmapped, single or multi-component)
        positions: Atomic positions in Angstroms, shape (n_atoms, 3)
        cell: Unit cell vectors or None
        forcefield: OpenFF ForceField object
        platform: OpenMM Platform or None for auto-selection

    Returns:
        energy: Energy in eV
        forces: Forces in eV/Å, shape (n_atoms, 3)
    """
    from openff.toolkit import Topology

    # Build molecule with conformer
    mol = build_openff_molecule(smiles, positions)

    # Create topology and system
    topology = Topology.from_molecules([mol])
    topology.box_vectors = get_box_vectors(cell)

    system = forcefield.create_openmm_system(
        topology,
        charge_from_molecules=[mol],
        allow_nonintegral_charges=True,
    )

    # Run OpenMM calculation
    positions_nm = mol.conformers[0].m_as(unit.nanometer)
    integrator = openmm.VerletIntegrator(1.0 * omm_unit.femtoseconds)
    context = (
        openmm.Context(system, integrator, platform)
        if platform is not None
        else openmm.Context(system, integrator)
    )
    context.setPositions(positions_nm * omm_unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)

    # Convert units: kJ/mol -> eV, kJ/mol/nm -> eV/Å
    energy_kj = state.getPotentialEnergy().value_in_unit(omm_unit.kilojoule_per_mole)
    energy_ev = energy_kj * KJ_MOL_TO_EV

    forces_kj_nm = state.getForces(asNumpy=True).value_in_unit(
        omm_unit.kilojoule_per_mole / omm_unit.nanometer
    )
    forces_ev_ang = forces_kj_nm * KJ_MOL_NM_TO_EV_ANG

    del context
    del integrator

    return energy_ev, forces_ev_ang


def compute_force_magnitudes(forces: np.ndarray) -> np.ndarray:
    """Compute magnitude of force on each atom."""
    return np.linalg.norm(forces, axis=1)


def compute_force_angle(f1: np.ndarray, f2: np.ndarray) -> float:
    """Compute angle between two force vectors in degrees using dot product.

    Returns angle in degrees. Returns NaN if either force is zero.
    """
    norm1 = np.linalg.norm(f1)
    norm2 = np.linalg.norm(f2)

    if norm1 < 1e-10 or norm2 < 1e-10:
        return np.nan

    cos_angle = np.dot(f1, f2) / (norm1 * norm2)
    # Clamp to [-1, 1] to handle numerical errors
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Determine which potentials to use
    use_rdkit = args.potentials in ("rdkit", "both")
    use_openff = args.potentials in ("openff", "both")

    lmdb_path = args.lmdb.expanduser().resolve()
    if not lmdb_path.exists():
        raise FileNotFoundError(f"LMDB file not found: {lmdb_path}")

    env = lmdb.open(
        str(lmdb_path),
        subdir=False,
        readonly=True,
        lock=False,
        map_size=1 << 40,
        meminit=False,
    )

    # Only load OpenFF forcefield if needed
    forcefield = ForceField(args.forcefield) if use_openff else None
    platform = (
        openmm.Platform.getPlatformByName(args.platform)
        if args.platform and use_openff
        else None
    )

    stats = {"total": 0, "success": 0, "failure": 0}
    failures: dict[str, int] = collections.Counter()

    # CSV file setup - columns depend on selected potentials
    csv_path = args.output_csv.expanduser().resolve()
    csv_columns = [
        "entry_id",
        "moses_id",
        "conformation_id",
        "smiles",
        "num_atoms",
        "energy_gt_eV",
        "avg_force_mag_gt_eV_A",
        "total_force_mag_gt_eV_A",
    ]
    if use_rdkit:
        csv_columns.extend(
            [
                "energy_rdkit_eV",
                "avg_force_mag_rdkit_eV_A",
                "total_force_mag_rdkit_eV_A",
                "avg_mag_diff_rdkit_gt_eV_A",
                "avg_angle_rdkit_gt_deg",
            ]
        )
    if use_openff:
        csv_columns.extend(
            [
                "energy_openff_eV",
                "avg_force_mag_openff_eV_A",
                "total_force_mag_openff_eV_A",
                "avg_mag_diff_openff_gt_eV_A",
                "avg_angle_openff_gt_deg",
            ]
        )
    if use_rdkit and use_openff:
        csv_columns.extend(
            [
                "avg_mag_diff_rdkit_openff_eV_A",
                "avg_angle_rdkit_openff_deg",
            ]
        )

    # Accumulators for summary statistics
    all_gt_magnitudes = []
    all_rdkit_magnitudes = []
    all_openff_magnitudes = []
    all_diff_rdkit_gt = []
    all_diff_openff_gt = []
    all_diff_rdkit_openff = []
    all_angle_rdkit_gt = []
    all_angle_openff_gt = []
    all_angle_rdkit_openff = []
    all_energy_gt = []
    all_energy_rdkit = []
    all_energy_openff = []

    entry_iter = iter_entries(env)
    iterator = (
        tqdm(entry_iter, desc=f"Processing {lmdb_path.name}")
        if args.progress
        else entry_iter
    )

    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
    csv_writer.writeheader()

    try:
        for entry_id, entry in iterator:
            if args.max_entries is not None and stats["total"] >= args.max_entries:
                break

            stats["total"] += 1
            try:
                smiles = entry["smiles"]
                positions = np.asarray(entry["positions"], dtype=np.float64)
                cell = entry.get("cell")
                # Handle different ID field names across datasets
                moses_id = entry.get("moses_id", entry.get("system_id", ""))
                conformation_id = entry.get("conformation_id", "")

                # Ground truth (already in eV and eV/Å)
                gt_energy = entry["data"]["energy"][
                    0
                ]  # First (usually only) energy value
                gt_forces = np.asarray(entry["data"]["forces"], dtype=np.float64)

                # Handle different force formats:
                # - Some datasets store forces as (num_atoms, 3)
                # - Others store as flat array (num_atoms * 3,) that needs reshaping
                num_atoms = len(positions)
                if gt_forces.ndim == 1:
                    gt_forces = gt_forces.reshape(num_atoms, 3)

                # Compute GT force magnitudes
                gt_mag = compute_force_magnitudes(gt_forces)

                # Initialize optional results
                rdkit_energy, rdkit_forces, rdkit_mag = None, None, None
                openff_energy, openff_forces, openff_mag = None, None, None

                # RDKit energy and forces (if enabled)
                if use_rdkit:
                    rdkit_energy, rdkit_forces = get_rdkit_energy_forces(
                        smiles, positions
                    )
                    rdkit_mag = compute_force_magnitudes(rdkit_forces)

                # OpenFF energy and forces (if enabled)
                if use_openff:
                    openff_energy, openff_forces = get_openff_energy_forces(
                        smiles, positions, cell, forcefield, platform
                    )
                    openff_mag = compute_force_magnitudes(openff_forces)

                # Build CSV row
                row = {
                    "entry_id": entry_id,
                    "moses_id": moses_id,
                    "conformation_id": conformation_id,
                    "smiles": smiles,
                    "num_atoms": num_atoms,
                    "energy_gt_eV": gt_energy,
                    "avg_force_mag_gt_eV_A": np.mean(gt_mag),
                    "total_force_mag_gt_eV_A": np.sum(gt_mag),
                }

                # RDKit metrics
                if use_rdkit:
                    diff_rdkit_gt = np.abs(rdkit_mag - gt_mag)
                    angles_rdkit_gt = []
                    for i in range(num_atoms):
                        angle = compute_force_angle(rdkit_forces[i], gt_forces[i])
                        if not np.isnan(angle):
                            angles_rdkit_gt.append(angle)

                    row.update(
                        {
                            "energy_rdkit_eV": rdkit_energy,
                            "avg_force_mag_rdkit_eV_A": np.mean(rdkit_mag),
                            "total_force_mag_rdkit_eV_A": np.sum(rdkit_mag),
                            "avg_mag_diff_rdkit_gt_eV_A": np.mean(diff_rdkit_gt),
                            "avg_angle_rdkit_gt_deg": np.mean(angles_rdkit_gt)
                            if angles_rdkit_gt
                            else np.nan,
                        }
                    )

                    all_rdkit_magnitudes.extend(rdkit_mag.tolist())
                    all_diff_rdkit_gt.extend(diff_rdkit_gt.tolist())
                    all_angle_rdkit_gt.extend(angles_rdkit_gt)
                    all_energy_rdkit.append(rdkit_energy)

                # OpenFF metrics
                if use_openff:
                    diff_openff_gt = np.abs(openff_mag - gt_mag)
                    angles_openff_gt = []
                    for i in range(num_atoms):
                        angle = compute_force_angle(openff_forces[i], gt_forces[i])
                        if not np.isnan(angle):
                            angles_openff_gt.append(angle)

                    row.update(
                        {
                            "energy_openff_eV": openff_energy,
                            "avg_force_mag_openff_eV_A": np.mean(openff_mag),
                            "total_force_mag_openff_eV_A": np.sum(openff_mag),
                            "avg_mag_diff_openff_gt_eV_A": np.mean(diff_openff_gt),
                            "avg_angle_openff_gt_deg": np.mean(angles_openff_gt)
                            if angles_openff_gt
                            else np.nan,
                        }
                    )

                    all_openff_magnitudes.extend(openff_mag.tolist())
                    all_diff_openff_gt.extend(diff_openff_gt.tolist())
                    all_angle_openff_gt.extend(angles_openff_gt)
                    all_energy_openff.append(openff_energy)

                # Cross-comparison between RDKit and OpenFF (if both enabled)
                if use_rdkit and use_openff:
                    diff_rdkit_openff = np.abs(rdkit_mag - openff_mag)
                    angles_rdkit_openff = []
                    for i in range(num_atoms):
                        angle = compute_force_angle(rdkit_forces[i], openff_forces[i])
                        if not np.isnan(angle):
                            angles_rdkit_openff.append(angle)

                    row.update(
                        {
                            "avg_mag_diff_rdkit_openff_eV_A": np.mean(
                                diff_rdkit_openff
                            ),
                            "avg_angle_rdkit_openff_deg": np.mean(angles_rdkit_openff)
                            if angles_rdkit_openff
                            else np.nan,
                        }
                    )

                    all_diff_rdkit_openff.extend(diff_rdkit_openff.tolist())
                    all_angle_rdkit_openff.extend(angles_rdkit_openff)

                csv_writer.writerow(row)

                # Accumulate GT stats
                all_gt_magnitudes.extend(gt_mag.tolist())
                all_energy_gt.append(gt_energy)

                stats["success"] += 1

            except Exception as exc:
                stats["failure"] += 1
                failures[type(exc).__name__] += 1
                logging.exception("Entry %d failed: %s", entry_id, exc)

    finally:
        csv_file.close()
        if args.progress and hasattr(iterator, "close"):
            iterator.close()
        if hasattr(entry_iter, "close"):
            entry_iter.close()
        env.close()

    # Print summary to console
    print("\n" + "=" * 70)
    print("Force and Energy Comparison Summary")
    print("=" * 70)
    print(f"LMDB file:              {lmdb_path}")
    print(f"Potentials:             {args.potentials}")
    if use_openff:
        print(f"OpenFF force field:     {args.forcefield}")
    print(f"CSV output:             {csv_path}")
    print(f"Entries processed:      {stats['total']}")
    print(f"Successful evaluations: {stats['success']}")
    print(f"Failed evaluations:     {stats['failure']}")
    if stats["total"]:
        print(
            f"Success rate:           {100.0 * stats['success'] / stats['total']:.2f}%"
        )

    print("\n" + "-" * 70)
    print("Average Energies (eV)")
    print("-" * 70)
    if all_energy_gt:
        print(
            f"Ground Truth:  {np.mean(all_energy_gt):12.4f} ± {np.std(all_energy_gt):.4f}"
        )
    if all_energy_rdkit:
        print(
            f"RDKit (MMFF):  {np.mean(all_energy_rdkit):12.4f} ± {np.std(all_energy_rdkit):.4f}"
        )
    if all_energy_openff:
        print(
            f"OpenFF:        {np.mean(all_energy_openff):12.4f} ± {np.std(all_energy_openff):.4f}"
        )

    print("\n" + "-" * 70)
    print("Average Force Magnitudes (eV/Å)")
    print("-" * 70)
    if all_gt_magnitudes:
        print(
            f"Ground Truth:  {np.mean(all_gt_magnitudes):.6f} ± {np.std(all_gt_magnitudes):.6f}"
        )
    if all_rdkit_magnitudes:
        print(
            f"RDKit (MMFF):  {np.mean(all_rdkit_magnitudes):.6f} ± {np.std(all_rdkit_magnitudes):.6f}"
        )
    if all_openff_magnitudes:
        print(
            f"OpenFF:        {np.mean(all_openff_magnitudes):.6f} ± {np.std(all_openff_magnitudes):.6f}"
        )

    print("\n" + "-" * 70)
    print("Pairwise Force Magnitude Differences (eV/Å)")
    print("-" * 70)
    if all_diff_rdkit_gt:
        print(
            f"RDKit vs GT:     {np.mean(all_diff_rdkit_gt):.6f} ± {np.std(all_diff_rdkit_gt):.6f}"
        )
    if all_diff_openff_gt:
        print(
            f"OpenFF vs GT:    {np.mean(all_diff_openff_gt):.6f} ± {np.std(all_diff_openff_gt):.6f}"
        )
    if all_diff_rdkit_openff:
        print(
            f"RDKit vs OpenFF: {np.mean(all_diff_rdkit_openff):.6f} ± {np.std(all_diff_rdkit_openff):.6f}"
        )

    print("\n" + "-" * 70)
    print("Pairwise Angles Between Force Vectors (degrees)")
    print("-" * 70)
    if all_angle_rdkit_gt:
        print(
            f"RDKit vs GT:     {np.mean(all_angle_rdkit_gt):.2f} ± {np.std(all_angle_rdkit_gt):.2f}"
        )
    if all_angle_openff_gt:
        print(
            f"OpenFF vs GT:    {np.mean(all_angle_openff_gt):.2f} ± {np.std(all_angle_openff_gt):.2f}"
        )
    if all_angle_rdkit_openff:
        print(
            f"RDKit vs OpenFF: {np.mean(all_angle_rdkit_openff):.2f} ± {np.std(all_angle_rdkit_openff):.2f}"
        )

    if failures:
        print("\n" + "-" * 70)
        print("Failure breakdown:")
        print("-" * 70)
        for reason, count in failures.most_common():
            print(f"  - {reason}: {count}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
