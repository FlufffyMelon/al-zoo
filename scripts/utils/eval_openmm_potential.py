#!/usr/bin/env python
"""
Evaluate conformations stored in an LMDB dataset with the minimalist
OpenFF → Interchange → OpenMM workflow (no project-specific helpers).
"""

from __future__ import annotations

import argparse
import collections
import logging
from pathlib import Path
from typing import Dict, Iterable

import lmdb
import numpy as np
import orjson
import zlib
from tqdm import tqdm

import openmm
from openmm import unit as omm_unit
from openff.interchange import Interchange
from openff.toolkit import ForceField, Molecule
from openff.units import unit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate LMDB conformations with OpenFF + OpenMM."
    )
    parser.add_argument(
        "--lmdb",
        required=True,
        type=Path,
        help="Path to the LMDB dataset (e.g., data/train_medium.lmdb).",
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
    return parser.parse_args()


def read_db_length(txn: lmdb.Transaction) -> int:
    encoded = txn.get(b"db_length")
    if encoded is None:
        raise RuntimeError("db_length key missing from LMDB.")
    return orjson.loads(zlib.decompress(encoded))


def iter_entries(env: lmdb.Environment) -> Iterable[Tuple[int, Dict]]:
    with env.begin(write=False) as txn:
        total = read_db_length(txn)
        for idx in range(1, total + 1):
            raw = txn.get(str(idx).encode("ascii"))
            if raw is None:
                logging.warning("Entry %d missing; skipping.", idx)
                continue
            yield idx, orjson.loads(zlib.decompress(raw))


def build_molecule(smiles: str, positions: list[list[float]]) -> Molecule:
    molecule = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
    coords = np.asarray(positions, dtype=np.float64)
    if coords.shape != (molecule.n_atoms, 3):
        raise ValueError(
            f"Coordinate array {coords.shape} does not match molecule atom count "
            f"{molecule.n_atoms}."
        )
    conformer = unit.Quantity(coords, unit.angstrom)
    molecule._conformers = []
    molecule.add_conformer(conformer)
    molecule.assign_partial_charges(partial_charge_method="gasteiger")
    return molecule


def get_box_vectors(cell: list[list[float]] | None) -> unit.Quantity:
    default_box = unit.Quantity(np.eye(3) * 4.0, unit.nanometer)
    if cell is None:
        return default_box
    cell_np = np.asarray(cell, dtype=np.float64)
    if cell_np.shape != (3, 3) or np.allclose(cell_np, 0.0):
        return default_box
    return unit.Quantity(cell_np, unit.angstrom)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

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
    forcefield = ForceField(args.forcefield)
    platform = (
        openmm.Platform.getPlatformByName(args.platform) if args.platform else None
    )

    stats = {"total": 0, "success": 0, "failure": 0}
    failures: dict[str, int] = collections.Counter()

    entry_iter = iter_entries(env)
    iterator = (
        tqdm(entry_iter, desc=f"Evaluating {lmdb_path.name}")
        if args.progress
        else entry_iter
    )

    try:
        for entry_id, entry in iterator:
            if args.max_entries is not None and stats["total"] >= args.max_entries:
                break

            stats["total"] += 1
            try:
                molecule = build_molecule(entry["smiles"], entry["positions"])
                topology = molecule.to_topology()
                topology.box_vectors = get_box_vectors(entry.get("cell"))
                interchange = Interchange.from_smirnoff(
                    force_field=forcefield,
                    topology=topology,
                    charge_from_molecules=[molecule],
                    allow_nonintegral_charges=True,
                )
                positions_nm = np.asarray(molecule.conformers[0].m_as(unit.nanometer))
                interchange.positions = unit.Quantity(positions_nm, unit.nanometer)

                system = interchange.to_openmm()
                integrator = openmm.VerletIntegrator(1.0 * omm_unit.femtoseconds)
                context = (
                    openmm.Context(system, integrator, platform)
                    if platform is not None
                    else openmm.Context(system, integrator)
                )
                context.setPositions(positions_nm * omm_unit.nanometer)
                state = context.getState(getEnergy=True, getForces=True)
                _ = state.getPotentialEnergy().value_in_unit(
                    omm_unit.kilojoule_per_mole
                )
                _ = state.getForces(asNumpy=True).value_in_unit(
                    omm_unit.kilojoule_per_mole / omm_unit.nanometer
                )
                del context
                del integrator
                stats["success"] += 1
            except Exception as exc:  # noqa: BLE001
                stats["failure"] += 1
                failures[type(exc).__name__] += 1
                logging.exception("Entry %d failed: %s", entry_id, exc)
    finally:
        if args.progress and hasattr(iterator, "close"):
            iterator.close()
        if hasattr(entry_iter, "close"):
            entry_iter.close()
        env.close()

    print("\nOpenMM/OpenFF evaluation summary")
    print("--------------------------------")
    print(f"LMDB file:              {lmdb_path}")
    print(f"Force field:            {args.forcefield}")
    if args.platform:
        print(f"OpenMM platform:        {args.platform}")
    print(f"Entries processed:      {stats['total']}")
    print(f"Successful evaluations: {stats['success']}")
    print(f"Failed evaluations:     {stats['failure']}")
    if stats["total"]:
        print(
            f"Success rate:           {100.0 * stats['success'] / stats['total']:.2f}%"
        )
    if failures:
        print("\nFailure breakdown:")
        for reason, count in failures.most_common():
            print(f"  - {reason}: {count}")


if __name__ == "__main__":
    main()
