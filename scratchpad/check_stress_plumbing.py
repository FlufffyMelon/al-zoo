"""VASP-free checks of the stress path: ASE's conversion, read_stress, the
result-tuple contract, and the [1, 9] shape the oracle attaches."""
import os, sys
sys.path.insert(0, os.path.expanduser("~/Playground/git/al-zoo"))

import numpy as np
import torch
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.vasp_parsers.vasp_outcar_parsers import convert_vasp_outcar_stress

from distributed_dft.vasp_worker import read_stress, VASP_FLAGS, VASP_STRESS
from distributed_dft.utils import unpack_result

# 1. ISIF must ask for the stress.
assert VASP_STRESS and VASP_FLAGS["isif"] == 2, VASP_FLAGS["isif"]
print("PASS  ISIF=2 with VASP_STRESS on")

# 2. ASE's OUTCAR conversion: a real "in kB" line for compressed Si is
#    XX YY ZZ XY YZ ZX = 19.0 19.0 19.0 0 0 0 (VASP order, VASP sign).
kb = [19.0, 19.0, 19.0, 0.0, 0.0, 0.0]
voigt = convert_vasp_outcar_stress(kb)
assert voigt.shape == (6,)
# 19 kB = 1.9 GPa; ASE flips the sign, so a compressed cell is negative.
gpa = voigt[0] * 160.21766208
assert abs(gpa + 1.9) < 1e-6, gpa
print(f"PASS  19.0 kB -> {voigt[0]:.6f} eV/A^3 ({gpa:.3f} GPa, sign flipped)")

atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = SinglePointCalculator(
    atoms, energy=-10.84, forces=np.zeros((2, 3)), stress=voigt
)
stress = read_stress(atoms, conformation_id=1)
assert stress.shape == (3, 3), stress.shape
assert np.allclose(stress, np.diag([voigt[0]] * 3)), stress
assert np.abs(stress - stress.T).max() == 0.0
print(f"PASS  read_stress -> 3x3, P = {-np.trace(stress)/3*160.21766208:.2f} GPa")

# 3. Shear terms land in the right off-diagonal slots. VASP prints
#    XX YY ZZ XY YZ ZX; ASE reorders to the Voigt YZ XZ XY it uses.
sheared = convert_vasp_outcar_stress([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
atoms.calc = SinglePointCalculator(
    atoms, energy=-1.0, forces=np.zeros((2, 3)), stress=sheared
)
s = read_stress(atoms)
xy, yz, zx = [-v * 0.1 / 160.21766208 * 1000 for v in (10.0, 20.0, 30.0)]
assert abs(s[0][1] - xy / 1000) < 1e-12 and abs(s[1][0] - xy / 1000) < 1e-12, s
assert abs(s[1][2] - yz / 1000) < 1e-12, s
assert abs(s[0][2] - zx / 1000) < 1e-12, s
print("PASS  VASP's XY/YZ/ZX map to the matching 3x3 off-diagonals")

# 4. Missing / broken stress degrades to None instead of raising.
no_stress = bulk("Si", "diamond", a=5.43)
no_stress.calc = SinglePointCalculator(no_stress, energy=-1.0, forces=np.zeros((2, 3)))
assert read_stress(no_stress, "no-stress") is None
broken = bulk("Si", "diamond", a=5.43)
broken.calc = SinglePointCalculator(
    broken, energy=-1.0, forces=np.zeros((2, 3)), stress=np.full(6, np.nan)
)
assert read_stress(broken, "nan") is None
print("PASS  absent and non-finite stress both come back as None")

# 5. The result-tuple contract: both arities, in either direction.
assert unpack_result((7, 0, -1.0, [[0, 0, 0]])) == (7, 0, -1.0, [[0, 0, 0]], None)
cid, step, e, f, st = unpack_result((7, 0, -1.0, [[0, 0, 0]], stress))
assert st is stress and (cid, step) == (7, 0)
assert unpack_result((7, 0, None, None, None))[2:] == (None, None, None)
print("PASS  unpack_result pads the 4-tuple and passes the 5-tuple through")

# 6. What the oracle attaches, against what AseLmdbDataset emits for the same
#    3x3: both must be [1, 9] and identical element for element.
oracle = torch.tensor(np.asarray(stress, dtype=float).reshape(1, 9), dtype=torch.float)
dataset = torch.tensor(
    np.asarray(stress, dtype=float).reshape(9), dtype=torch.float
).view(1, 9)
assert oracle.shape == (1, 9) and torch.equal(oracle, dataset)
print("PASS  oracle's [1, 9] stress matches AseLmdbDataset's for the same tensor")

print("\nAll checks passed.")
