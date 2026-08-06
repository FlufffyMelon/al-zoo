from .dimenetplusplus import DimeNetPlusPlusPotential
from .dimenetplusplus_oc import DimeNetPlusPlusWrap
from .dimenetplusplus_mve import DimeNetPlusPlusMVE
from .dimenetplusplus_deep_evidential import DimeNetPlusPlusDeepEvidential
from .gemnet_oc import GemNetOC, GemNetOCCharges
from .painn import PaiNN

__all__ = [
    "DimeNetPlusPlusPotential",
    "DimeNetPlusPlusWrap",
    "DimeNetPlusPlusMVE",
    "DimeNetPlusPlusDeepEvidential",
    "GemNetOC",
    "GemNetOCCharges",
    "PaiNN",
    "EquiformerV3MVE",
]


def __getattr__(name):
    # EquiformerV3 pulls in fairchem-core and e3nn. Import it lazily so runs that
    # only use the DimeNet/GemNet/PaiNN models do not need those installed.
    if name == "EquiformerV3MVE":
        from .equiformer_v3_mve import EquiformerV3MVE

        return EquiformerV3MVE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
