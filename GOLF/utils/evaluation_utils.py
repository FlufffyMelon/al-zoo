import json
import math
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import lmdb
import numpy as np
import orjson
import torch

# How close to the relaxed structure counts as success. Defined here so the
# training stats below and GOLF/evaluate.py score the same thing.
#
# Molecular (Hartree): 1 kcal/mol for the whole system, the usual
# chemical-accuracy bar. A molecule has a fixed atom count, so per-system and
# per-atom say the same thing and this stays comparable with published numbers.
KCAL2HARTREE = 0.0015936

# Materials (eV): per **atom**. A crystal's cell is an arbitrary choice -- the
# same physics in a doubled supercell doubles a per-system error -- so a
# per-system bar holds a big cell to a stricter standard than a small one for no
# physical reason. Measured on MPTrj: two cells relaxed to an identical
# 2.8 meV/atom, and a per-system bar passed the 4-atom one while failing the
# 28-atom one.
#
# 1 meV/atom is the Delta-gauge scale, where independent DFT codes agree on the
# same solid (Lejaeghere et al., Science 351, aad3000 (2016)): "found the
# minimum". 25 meV/atom is kT at 300 K, also roughly where observed inorganic
# polymorphs sit (median ~15 meV/atom above the hull): "close enough that room
# temperature washes out the difference". Both are reported, because the strict
# one reads 0% until the policy is genuinely good and the thermal one is what
# shows progress before that.
EV_PER_ATOM_SUCCESS_THRESHOLD = 0.001
EV_PER_ATOM_THERMAL_THRESHOLD = 0.025

# Floor on the *cell* energy a frame must have to spare before its optimisation
# is scored at all, on top of the per-atom floor. The two catch different things
# and a frame has to clear both.
#
# Per atom: is the frame actually off its minimum, or already there?
# Per cell: is the gap bigger than the noise the comparison is made through?
# That noise does not scale down with cell size. Measured on this setup: the
# oracle reproduces MPTrj labels to |mean| 4.4 meV/atom, ~66 meV on a median
# 15-atom cell, and `final_energy` itself is only good to MPTrj's own +/-10
# meV/atom filter -- which over 145748 rows leaves 3026 frames (2.1%) sitting
# more than 100 meV/cell *below* their own relaxed reference, median 40 atoms.
# Against a median headroom of 16.5 meV/cell, most frames carry no measurable
# signal at all, and scoring them reports the noise.
EV_PER_CELL_HEADROOM_THRESHOLD = 0.05


def has_optimisation_headroom(
    delta_initial_optimal: Optional[float],
    natoms: Optional[int] = None,
    energy_unit: str = "hartree",
) -> bool:
    """Is the initial structure far enough above the relaxed one to score a ratio?

    "Percent of the available energy recovered" divides by this gap, so it needs
    the gap to be real. For materials it often is not: an MPTrj frame can *be*
    the relaxed structure (gap exactly 0, a division by zero) or sit just below
    it (gap negative, giving a backwards percentage), because the builder keeps
    frames from 10 meV/atom below the relaxed energy upwards. Measured over the
    dataset, the median frame is only 1 meV/atom above its relaxed structure.

    Materials frames have to clear both floors: per atom, that the frame is off
    its minimum at all, and per cell, that the gap is larger than the noise the
    comparison is made through. Neither implies the other -- a 200-atom cell can
    be 0.5 meV/atom off its minimum (nothing to recover, but 100 meV/cell) and a
    4-atom cell can be 5 meV/atom off (real per atom, but 20 meV/cell, under the
    scatter). The molecular path needs only one test, because 1 kcal/mol per
    system is already an absolute floor and the atom count is fixed.
    """
    if delta_initial_optimal is None or delta_initial_optimal <= 0:
        return False
    if energy_unit == "ev":
        if not natoms:
            return False
        return (
            delta_initial_optimal / natoms >= EV_PER_ATOM_SUCCESS_THRESHOLD
            and delta_initial_optimal >= EV_PER_CELL_HEADROOM_THRESHOLD
        )
    return delta_initial_optimal >= KCAL2HARTREE


@dataclass
class StepStats:
    n_iter: Optional[int] = None
    energy: Optional[float] = None
    force: Optional[np.ndarray] = None
    energy_ground_truth: Optional[float] = None
    force_ground_truth: Optional[np.ndarray] = None


@dataclass
class ConformationOptimizationStats:
    conformation_id: int
    initial_energy_ground_truth: float
    optimal_energy_ground_truth: float
    non_finite_action: bool = False
    non_finite_action_step: int = -1
    done_step: int = -1
    step2stats: Dict[int, StepStats] = field(default_factory=dict)
    # Needed only to score success, and only on the materials path, where the
    # threshold is per atom. Passed in explicitly rather than sniffed from the
    # energies: the caller knows which dataset it is optimising and this module
    # deliberately does not import the envs.
    natoms: Optional[int] = None
    energy_unit: str = "hartree"

    def success_flags(self, delta_to_optimal: float) -> Dict[str, int]:
        """Success verdicts for this pipeline's units.

        Empty when the answer is not defined: an eV run whose atom count was not
        supplied, or a frame with no room to improve on. The second case would
        otherwise score a free success -- a frame that starts at (or below) its
        reference passes any threshold without the policy doing anything, and
        15.4% of this dataset starts below it.
        """
        if self.energy_unit != "ev":
            return {"success": int(delta_to_optimal < KCAL2HARTREE)}
        if not self.natoms:
            return {}
        available = self.initial_energy_ground_truth - self.optimal_energy_ground_truth
        if not has_optimisation_headroom(available, self.natoms, self.energy_unit):
            return {}
        per_atom = delta_to_optimal / self.natoms
        return {
            "success": int(per_atom < EV_PER_ATOM_SUCCESS_THRESHOLD),
            "success_thermal": int(per_atom < EV_PER_ATOM_THERMAL_THRESHOLD),
        }

    def pct(self, energy_ground_truth: Optional[float]) -> Optional[float]:
        """Fraction of the available energy this step recovered.

        None when there is no available energy to speak of -- see
        has_optimisation_headroom; a materials frame can start at or below its
        relaxed structure, which would divide by zero or by a negative.
        """
        if energy_ground_truth is None:
            return None

        available = self.initial_energy_ground_truth - self.optimal_energy_ground_truth
        if not has_optimisation_headroom(available, self.natoms, self.energy_unit):
            return None
        return (self.initial_energy_ground_truth - energy_ground_truth) / available

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "conformation_id": int(self.conformation_id),
            "initial_energy_ground_truth": float(self.initial_energy_ground_truth),
            "optimal_energy_ground_truth": float(self.optimal_energy_ground_truth),
            "non_finite_action": bool(self.non_finite_action),
            "not_finite_action_step": int(self.non_finite_action_step),
            "done_step": int(self.done_step),
        }

        # Calculate delta between final energy and optimal energy, percent
        # of minimized energy & whether optimization was successful (see the
        # thresholds at the top of this module: 1 kcal/mol per system for
        # molecules, 1 and 25 meV per atom for materials).
        final_energy = self.step2stats[self.done_step].energy_ground_truth
        if final_energy is None:
            result["delta_to_optimal_energy"] = None
            result["success"] = 0
        else:
            result["delta_to_optimal_energy"] = float(
                final_energy - self.optimal_energy_ground_truth
            )
            result.update(self.success_flags(result["delta_to_optimal_energy"]))

        result["pct_of_minimized_energy"] = self.pct(final_energy)
        result["divergence"] = int(
            final_energy is None or final_energy > self.initial_energy_ground_truth
        )

        for step in sorted(self.step2stats.keys()):
            step_stats = self.step2stats[step]
            result[f"n_iter@step:{step}"] = float(step_stats.n_iter)
            pct = self.pct(step_stats.energy_ground_truth)
            if pct is not None:
                pct = float(pct)
            result[f"pct_of_minimized_energy@step:{step}"] = pct
            result[f"energy@step:{step}"] = float(step_stats.energy)
            if step_stats.energy_ground_truth is None:
                result[f"energy_gt@step:{step}"] = None
                result[f"energy_mse@step:{step}"] = None
            else:
                result[f"energy_gt@step:{step}"] = float(step_stats.energy_ground_truth)
                result[f"energy_mse@step:{step}"] = float(
                    (step_stats.energy - step_stats.energy_ground_truth) ** 2
                )

            if step_stats.force_ground_truth is None:
                result[f"force_mse@step:{step}"] = None
                result[f"force_norm@step:{step}"] = None
            else:
                result[f"force_mse@step:{step}"] = float(
                    np.mean((step_stats.force - step_stats.force_ground_truth) ** 2)
                )
                result[f"force_norm@step:{step}"] = float(
                    np.mean(np.linalg.norm(step_stats.force_ground_truth, ord="fro"))
                )
        return result


def convert_numpy_for_json(obj):
    """Convert numpy arrays and scalars to Python types for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_numpy_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_for_json(item) for item in obj]
    return obj


def log_conformation_optimization_stats(
    conformation_optimization_stats: ConformationOptimizationStats,
    evaluation_metrics_path: Path,
) -> None:
    with open(evaluation_metrics_path, "a") as file_obj:
        json.dump(conformation_optimization_stats.to_dict(), file_obj)
        file_obj.write("\r\n")


def reserve_db_ids(db_path: Path, db_ids: List[int]) -> None:
    env = lmdb.open(
        db_path,
        map_size=1 << 40,
        meminit=False,
        subdir=False,
        map_async=True,
        readonly=False,
        lock=True,
    )
    with env.begin(write=True) as txn:
        for db_id in db_ids:
            key = str(db_id).encode()

            # Check existing entries
            value = txn.get(key)
            if value is not None:
                # Update existing entry
                data = orjson.loads(zlib.decompress(value))
                data["reserve_id"] = db_id
                # Convert numpy arrays to Python lists for serialization
                json_safe_data = convert_numpy_for_json(data)
                txn.put(key, zlib.compress(orjson.dumps(json_safe_data)))
            else:
                # Create new placeholder entry
                txn.put(key, zlib.compress(orjson.dumps({"reserve_id": db_id})))

            # Verify single entry existence
            if txn.get(key, default=b"") == b"":
                raise RuntimeError(f"Failed to reserve ID {db_id}")


def write_to_db(
    db_path: Path,
    db_ids: List[int],
    molecules_list: List,  # List of torch_geometric.data.Data objects
    smiles_list: List[str],
    initial_energies: List[float],
    optimal_energies: List[float],
) -> None:
    assert len(db_ids) == len(molecules_list)
    env = lmdb.open(
        db_path,
        map_size=1 << 40,
        meminit=False,
        subdir=False,
        map_async=True,
        readonly=False,
        lock=True,
    )
    with env.begin(write=True) as txn:
        for db_id, molecule, smiles, initial_energy, optimal_energy in zip(
            db_ids, molecules_list, smiles_list, initial_energies, optimal_energies
        ):
            key = str(db_id).encode()
            value = txn.get(key)
            if value is None:
                raise RuntimeError(f"DB ID {db_id} not found in LMDB")

            # Deserialize data
            data = orjson.loads(zlib.decompress(value))

            # Remove reservation flag
            if "reserve_id" in data:
                del data["reserve_id"]

            # Update atom data from torch_geometric.data.Data object
            data["numbers"] = molecule.z.cpu().numpy()
            data["positions"] = molecule.pos.cpu().numpy()
            # If cell information exists in the molecule object, use it
            if hasattr(molecule, "cell"):
                data["cell"] = molecule.cell.cpu().numpy()
            else:
                # Otherwise set a default cell (non-periodic)
                data["cell"] = np.zeros((3, 3))

            data["smiles"] = smiles
            data["data"] = {
                "initial_energy": initial_energy,
                "optimal_energy": optimal_energy,
            }

            # Convert numpy arrays to Python lists for serialization
            json_safe_data = convert_numpy_for_json(data)

            # Serialize and store updated data
            txn.put(key, zlib.compress(orjson.dumps(json_safe_data)))


def update_data_in_db(
    db_path: Path, db_id: int, energy: float, force: np.ndarray
) -> None:
    env = lmdb.open(
        db_path,
        map_size=1 << 40,
        meminit=False,
        subdir=False,
        map_async=True,
        readonly=False,
        lock=True,
    )
    with env.begin(write=True) as txn:
        key = str(db_id).encode()
        value = txn.get(key)
        if value is None:
            raise RuntimeError(f"DB ID {db_id} not found in LMDB")

        data = orjson.loads(zlib.decompress(value))
        data["data"]["final_energy"] = energy
        data["data"]["final_forces"] = force

        # Convert numpy arrays to Python lists for serialization
        json_safe_data = convert_numpy_for_json(data)

        txn.put(key, zlib.compress(orjson.dumps(json_safe_data)))


def get_atomization_energy(
    db_path: Path,
    conformation_id: int,
    atomrefs: torch.Tensor,
) -> float:
    # Open the LMDB database in readonly mode
    env = lmdb.open(
        str(db_path),
        map_size=1 << 40,
        meminit=False,
        subdir=False,
        map_async=True,
        readonly=True,
        lock=False,
    )

    with env.begin(write=False) as txn:
        # Retrieve molecule data using conformation_id as key
        value = txn.get(f"{conformation_id}".encode("ascii"))
        if value is None:
            raise ValueError(
                f"Molecule with conformation_id {conformation_id} not found in the database."
            )
        atomic_numbers = orjson.loads(zlib.decompress(value)).get("numbers")

    return atomrefs[atomic_numbers].sum()


def aggregate2string(
    stats: Dict[str, List[float]],
    pct_min_threshold: float,
    pct_max_threshold: float,
    digits: int = 3,
) -> Dict[str, tuple[str, str]]:
    stats_mean_std = {}
    for key, value in stats.items():
        min_threshold = -math.inf
        max_threshold = math.inf
        if "pct" in key:
            min_threshold = pct_min_threshold
            max_threshold = pct_max_threshold

        value = np.asarray(value)
        mask = (value >= min_threshold) & (value <= max_threshold)
        value = value[mask]
        mean_string = f"{round(value.mean(), digits)}"
        std_string = f"{round(value.std(ddof=0), digits)}"
        stats_mean_std[key] = mean_string, std_string

    return stats_mean_std


def print_stats_table(n_conf: int, stats2strings: Dict[str, tuple[str, str]]) -> None:
    name_width = max(map(len, stats2strings.keys()))
    mean_width = max(map(len, (value[0] for value in stats2strings.values())))
    std_width = max(map(len, (value[1] for value in stats2strings.values())))
    dashes = "-" * (name_width + mean_width + std_width + 12)
    lines = [dashes]
    header = f"| n_conf = {n_conf}"
    header += " " * (len(dashes) - len(header) - 1)
    header += "|"
    lines.append(header)
    lines.append(dashes)
    for name, (mean, std) in stats2strings.items():
        name_space = " " * (name_width - len(name))
        mean_space = " " * (mean_width - len(mean))
        std_space = " " * (std_width - len(std))
        lines.append(
            f"| {name}{name_space} | {mean}{mean_space} +/- {std}{std_space} |"
        )
    lines.append(dashes)
    print("\n", "\n".join(lines), sep="", flush=True)


def read_metrics(path: Path) -> List[Dict[str, Any]]:
    metrics = []
    with open(path, "r") as file_obj:
        for line in file_obj:
            line = line.strip()
            if line == "":
                continue

            metrics.append(json.loads(line))

    return metrics


def reconcile_results_db_and_evaluation_metrics(
    results_db_path: Path, evaluation_metrics_path: Path
) -> None:
    metrics = sorted(
        read_metrics(evaluation_metrics_path),
        key=lambda metric: metric["conformation_id"],
    )
    metrics_ids = []
    for metric in metrics:
        if len(metrics_ids) == 0 or metric["conformation_id"] == metrics_ids[-1] + 1:
            metrics_ids.append(metric["conformation_id"])
        else:
            break

    all_db_ids = []
    env = lmdb.open(
        results_db_path,
        map_size=1 << 40,
        meminit=False,
        subdir=False,
        map_async=True,
        readonly=False,
        lock=False,
    )
    with env.begin(write=False) as txn:
        cursor = txn.cursor()
        for key, _ in cursor:
            try:
                db_id = int(key.decode())
                all_db_ids.append(db_id)
            except (ValueError, UnicodeDecodeError):
                # Skip keys that are not integers
                continue
    all_db_ids.sort()

    db_ids = []
    for idx in all_db_ids:
        if len(db_ids) == 0 or idx == db_ids[-1] + 1:
            db_ids.append(idx)
        else:
            break

    db_ids_to_delete = set(all_db_ids) - set(db_ids)

    assert metrics_ids[0] == db_ids[0]
    if len(metrics_ids) < len(db_ids):
        db_ids_to_delete |= set(db_ids[len(metrics_ids) :])
    elif len(metrics_ids) > len(db_ids):
        metrics_ids = metrics_ids[: len(db_ids)]

    with env.begin(write=True) as txn:
        for db_id in db_ids_to_delete:
            key = str(db_id).encode()
            txn.delete(key)

    metrics_ids = set(metrics_ids)
    with open(evaluation_metrics_path, "w") as file_obj:
        for metric in metrics:
            if metric["conformation_id"] in metrics_ids:
                json.dump(metric, file_obj)
                file_obj.write("\r\n")
