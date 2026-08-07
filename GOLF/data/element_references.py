"""Per-element energy references for materials datasets.

MPTrj stores uncorrected total energies, which are dominated by composition: a
plain MSE on them mostly measures "how many atoms of which element", not the
structural signal the model should learn. Upstream EquiformerV3 subtracts a
linear per-element reference before training, and this module is the shared
source of those coefficients so the three consumers stay consistent:

- ``AseLmdbDataset``  (baseline pretraining / GOLF eval labels)
- ``AseLmdbEnv``      (GOLF rollout labels)
- ``DFTOracle``       (fresh VASP energies, via its ``atomrefs`` argument)

If any one of them referenced energies differently, the model would be trained
against a moving target.
"""

import os
from typing import Optional

import numpy as np
import torch

# Shipped with the repo: coefficients (eV) indexed by atomic number, taken from
# equiformer_v3 experimental/configs/omat24/mptrj/preprocessing/.
MPTRJ_ELEMENT_REFERENCES = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "references",
    "mptrj_energy_element_references.npz",
)


def load_element_references(
    path: Optional[str] = None, scale: float = 1.0
) -> torch.Tensor:
    """Load per-element reference energies as a tensor indexed by atomic number.

    Args:
        path: ``.npz`` holding a ``coeff`` array, or None for the bundled MPTrj
            references.
        scale: Multiplied into the coefficients. The references are in eV and
            the materials pipeline runs in eV, so the default of 1.0 is what
            that path uses; the argument exists for pipelines in other units.
    """
    path = path or MPTRJ_ELEMENT_REFERENCES
    with np.load(path) as data:
        if "coeff" not in data:
            raise KeyError(
                f"{path} has no 'coeff' array (found: {list(data.files)})."
            )
        coeff = np.asarray(data["coeff"], dtype=np.float64)

    return torch.tensor(coeff * scale, dtype=torch.float)


def resolve_element_references(spec, scale: float = 1.0) -> Optional[torch.Tensor]:
    """Turn a config value into a reference tensor (or None).

    Accepts ``None``/``False`` (no referencing), ``True`` (the bundled MPTrj
    references), or a path to an ``.npz``.
    """
    if spec is None or spec is False:
        return None
    if spec is True:
        return load_element_references(None, scale=scale)
    return load_element_references(str(spec), scale=scale)


def reference_energy(
    energy: float, atomic_numbers, references: Optional[torch.Tensor]
) -> float:
    """Subtract the summed per-element reference from a single structure's energy.

    ``energy`` and ``references`` must already be in the same units.
    """
    if references is None:
        return energy
    z = torch.as_tensor(atomic_numbers, dtype=torch.long)
    return energy - float(references[z].sum())
