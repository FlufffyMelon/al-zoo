from __future__ import annotations

from dataclasses import dataclass
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    import geometric.optimize as gt
    import geometric.molecule
    from geometric.engine import Engine
    from geometric.internal import (
        CartesianCoordinates,
        DelocalizedInternalCoordinates,
        PrimitiveInternalCoordinates,
    )
    from geometric.nifty import ang2bohr, bohr2ang
except Exception as e:  # pragma: no cover
    raise ImportError(
        "geomeTRIC is required for GeomeTRICConformationOptimizer. "
        "Install with `pip install geometric` (package name: geometric)."
    ) from e


_CHEMICAL_SYMBOLS: List[str] = [
    "X",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
]


def atomic_numbers_to_symbols(z: Iterable[int]) -> List[str]:
    symbols: List[str] = []
    for zi in z:
        if 0 <= int(zi) < len(_CHEMICAL_SYMBOLS):
            sym = _CHEMICAL_SYMBOLS[int(zi)]
        else:
            sym = "X"
        symbols.append(sym)
    return symbols


class PrefilledEngine(Engine):
    """geomeTRIC engine that returns a prefilled single-point result.

    This is used to support *batched* NN evaluation: we compute energy/gradient
    for multiple conformations at once using `Actor`, then prefill each engine,
    and finally call `Optimizer.calcEnergyForce()` which reads from `engine.calc`.
    """

    def __init__(self, molecule: geometric.molecule.Molecule):
        super().__init__(molecule)
        self._spcalc: Optional[Dict[str, np.ndarray]] = None

    def set_spcalc(self, *, energy: float, gradient: np.ndarray):
        grad = np.asarray(gradient, dtype=float).reshape(-1)
        self._spcalc = {"energy": float(energy), "gradient": grad}

    def calc(self, coords, dirname, read_data=False):  # noqa: D401 - geomeTRIC API
        if self._spcalc is None:
            raise RuntimeError(
                "PrefilledEngine.calc() was called before set_spcalc(). "
                "This indicates the batch-evaluation loop did not prefill results."
            )
        return self._spcalc

    # geomeTRIC may call these during step accept/reject; defaults are fine,
    # but we define explicit no-ops to be robust across versions.
    def save_guess_files(self, dirname):  # pragma: no cover
        return

    def load_guess_files(self, dirname):  # pragma: no cover
        return


@dataclass
class GeomeTRICObjects:
    opt: gt.Optimizer
    engine: PrefilledEngine


def build_geometric_optimizer(
    *,
    xyz_angstrom: np.ndarray,
    atomic_numbers: np.ndarray,
    params: gt.OptParams,
    coordsys: str = "tric",
    tmp_prefix: str = "golf_geometric_",
) -> GeomeTRICObjects:
    xyz_angstrom = np.asarray(xyz_angstrom, dtype=float).reshape(-1, 3)
    z = np.asarray(atomic_numbers, dtype=int).reshape(-1)

    mol = geometric.molecule.Molecule()
    mol.elem = atomic_numbers_to_symbols(z.tolist())
    mol.xyzs = [xyz_angstrom.copy()]
    if hasattr(mol, "build_topology"):
        mol.build_topology()

    engine = PrefilledEngine(mol)

    CoordSysDict = {
        "cart": (CartesianCoordinates, False, False),
        "prim": (PrimitiveInternalCoordinates, True, False),
        "dlc": (DelocalizedInternalCoordinates, True, False),
        "hdlc": (DelocalizedInternalCoordinates, False, True),
        "tric": (DelocalizedInternalCoordinates, False, False),
    }
    CoordClass, connect, addcart = CoordSysDict.get(coordsys.lower(), CoordSysDict["tric"])
    ic = CoordClass(mol, build=True, connect=connect, addcart=addcart)

    coords_bohr = xyz_angstrom.flatten() * ang2bohr
    tmpdir = tempfile.mkdtemp(suffix=".tmp", prefix=tmp_prefix)
    opt = gt.Optimizer(coords_bohr, mol, ic, engine, tmpdir, params, print_info=False)
    return GeomeTRICObjects(opt=opt, engine=engine)


def forces_to_geometric_gradient_bohr(forces_hartree_per_ang: np.ndarray) -> np.ndarray:
    """Convert forces (Hartree/Ang) to geomeTRIC gradient (Hartree/Bohr)."""
    forces = np.asarray(forces_hartree_per_ang, dtype=float).reshape(-1, 3)
    grad_ang = -forces
    grad_bohr = grad_ang * bohr2ang
    return grad_bohr.reshape(-1)


# --- Optional test-only profiler (monkey-patches geomeTRIC Optimizer methods) ---
_GEO_PROFILE_MS: Dict[str, float] = {}
_GEO_PROFILE_ORIG: Dict[str, Any] = {}
_GEO_PROFILE_ACTIVE = False


def reset_geometric_profiler():
    global _GEO_PROFILE_MS
    _GEO_PROFILE_MS = {}


def get_geometric_profiler_ms() -> Dict[str, float]:
    return dict(_GEO_PROFILE_MS)


def _add_ms(name: str, dt_s: float):
    _GEO_PROFILE_MS[name] = _GEO_PROFILE_MS.get(name, 0.0) + dt_s * 1000.0


def _wrap_optimizer_method(name: str, orig: Callable) -> Callable:
    def wrapped(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(self, *args, **kwargs)
        finally:
            _add_ms(name, time.perf_counter() - t0)

    return wrapped


def activate_geometric_profiler() -> None:
    """Monkey-patch geomeTRIC Optimizer methods once; accumulate wall time per call.

    Timings for nested calls (e.g. SortedEigenvalues inside evaluateStep) overlap
    and sum to more than the outer call — use this to see which subroutines dominate.
    """
    global _GEO_PROFILE_ACTIVE
    if _GEO_PROFILE_ACTIVE:
        return
    Opt = gt.Optimizer
    _names = [
        "optimize_step",  # trust region + internal displacement proposal
        "newCartesian",  # IC -> Cart update
        "calcEnergyForce",
        "evaluateStep",
        "prepareFirstStep",
        "UpdateHessian",
        "SortedEigenvalues",
        "refreshCoordinates",
        "checkCoordinateSystem",
    ]
    for name in _names:
        if not hasattr(Opt, name):
            continue
        orig = getattr(Opt, name)
        if name in _GEO_PROFILE_ORIG:
            continue
        _GEO_PROFILE_ORIG[name] = orig
        setattr(Opt, name, _wrap_optimizer_method(name, orig))
    _GEO_PROFILE_ACTIVE = True


def deactivate_geometric_profiler() -> None:
    """Restore original Optimizer methods (for tests)."""
    global _GEO_PROFILE_ACTIVE
    if not _GEO_PROFILE_ACTIVE:
        return
    Opt = gt.Optimizer
    for name, orig in list(_GEO_PROFILE_ORIG.items()):
        setattr(Opt, name, orig)
    _GEO_PROFILE_ORIG.clear()
    _GEO_PROFILE_ACTIVE = False


def maybe_cuda_sync():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass

