"""Pull a few small MPTrj frames, with their stored stress, for the oracle to redo.

Picks cells that are small enough to run quickly and whose elements all have an
MP-verified POTCAR installed -- the unverified nine carry tens of meV/atom of
their own and would confuse the comparison.
"""
import json, sys
import numpy as np
from fairchem.core.datasets import AseDBDataset

DB = "/home/khrabrov/equiformer_v3/mptrj/aselmdb_uncorrected_total_energy_aug"
# distributed_dft.vasp_worker.UNVERIFIED_POTCARS, by element.
UNVERIFIED = {"Ce", "Eu", "Gd", "Ge", "Li", "Na", "Pd", "Sm", "Tm"}
MAX_ATOMS = 8
WANT = 4

ds = AseDBDataset({"src": DB})
rng = np.random.default_rng(0)
out = []
for idx in rng.choice(len(ds), size=4000, replace=False):
    atoms = ds.get_atoms(int(idx))
    if len(atoms) > MAX_ATOMS:
        continue
    symbols = set(atoms.get_chemical_symbols())
    if symbols & UNVERIFIED:
        continue
    try:
        stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), dtype=float)
    except Exception:
        continue
    out.append({
        "idx": int(idx),
        "formula": atoms.get_chemical_formula(),
        "z": atoms.get_atomic_numbers().tolist(),
        "pos": atoms.get_positions().tolist(),
        "cell": [np.asarray(atoms.get_cell()).tolist()],
        "pbc": [np.asarray(atoms.get_pbc()).tolist()],
        "natoms": [len(atoms)],
        "label_energy": energy,
        "label_forces": forces.tolist(),
        "label_stress": stress.tolist(),
    })
    print(f"{idx}: {atoms.get_chemical_formula():10s} n={len(atoms)} "
          f"E={energy:.4f} eV  P={-np.trace(stress)/3*160.21766208:+.3f} GPa",
          file=sys.stderr)
    if len(out) == WANT:
        break

json.dump(out, open("/tmp/mptrj_stress_frames.json", "w"))
print(f"wrote {len(out)} frames", file=sys.stderr)
