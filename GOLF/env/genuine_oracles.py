import time
from typing import List, Optional

import numpy as np
import redis
import torch
from distributed_dft.golf_client import add_task, get_result
from distributed_dft.utils import unpack_result
from GOLF.env.basic_env import BasicEnv
from tqdm import tqdm

threshold = 0.0


class DFTOracle:
    def __init__(
        self,
        redis_conn: redis.Redis,
        atomrefs: Optional[torch.Tensor] = None,
        verbose: bool = False,
        wait_data_timeout: int = 600,
    ):
        self.atomrefs = atomrefs
        self.tasks = {}
        self.redis_conn = redis_conn
        self.verbose = verbose
        self.wait_data_timeout = wait_data_timeout

    def submit_tasks(
        self, previous_molecules, conformation_ids, initial_energies, env_steps, indices
    ):
        for i in indices:
            # Convert PyG Data object to dictionary with lists
            pyg_data_dict = {
                k: v.tolist() for k, v in previous_molecules[i].to_dict().items()
            }
            new_task = (conformation_ids[i], 0, pyg_data_dict)
            redis_task_id = add_task(self.redis_conn, new_task, verbose=self.verbose)

            # Store task information keyed by unique redis_task_id
            self.tasks[redis_task_id] = {
                "conformation_id": conformation_ids[i],
                "step": 0,
                "initial_energy": initial_energies[i],
                "env_step": env_steps[i],
                "obs": previous_molecules[i],
                "timestamp": time.time(),
                "redis_task_id": redis_task_id,
            }

    def get_data(self, eval=False):
        # Wait for all computations to finish
        results = self.wait_tasks()
        self.task_queue_full_flag = False

        # Check for force shape mismatches
        valid_results = []
        for (
            conformation_id,
            energy,
            force,
            stress,
            obs,
            initial_energy,
            env_step,
        ) in results:
            if force is not None:
                force_tensor = torch.tensor(force, dtype=torch.float)
                if force_tensor.size() != obs.pos.size():
                    print(
                        f"Force shape mismatch for conf {conformation_id}: "
                        f"Expected {obs.pos.size()}, got {force_tensor.size()}. This conformation will be skipped."
                    )
                    energy, force = None, None
                else:
                    obs.energy = torch.tensor([energy], dtype=torch.float)
                    obs.forces = torch.tensor(force, dtype=torch.float)
                    obs.env_step = torch.tensor([env_step], dtype=torch.long)
                    if stress is not None:
                        # [1, 9] so PyG batching yields [batch_size, 9], the
                        # shape both AseLmdbDataset emits and the model's stress
                        # head predicts. eV/Angstrom^3, ASE's sign convention,
                        # straight from the worker; element references are
                        # per-element energy constants and do not touch a
                        # stress. reshape, not view: ASE builds the 3x3 from the
                        # Voigt form and it is not contiguous.
                        obs.stress = torch.tensor(
                            np.asarray(stress, dtype=float).reshape(1, 9),
                            dtype=torch.float,
                        )
            valid_results.append((conformation_id, energy, obs, force, initial_energy))

        # Stress is optional -- the psi4 worker has none to give and the VASP one
        # can be run with VASP_STRESS=0 -- but a replay buffer that mixes
        # conformations with and without it fails much later and far away, as a
        # shape error on batch.stress inside the stress loss. Say it here, where
        # the cause (a half-finished worker rollout, most likely) is still in
        # view.
        labelled = [res for res in valid_results if res[1] is not None]
        with_stress = [
            res for res in labelled if getattr(res[2], "stress", None) is not None
        ]
        if 0 < len(with_stress) < len(labelled):
            print(
                f"Only {len(with_stress)}/{len(labelled)} labelled conformations "
                "came back with a stress. Mixing them in the replay buffer will "
                "break any stress loss; check that every worker runs the same "
                "vasp_worker.py and the same VASP_STRESS setting.",
                flush=True,
            )

        # In non-eval mode, filter out failed calculations (None energies) or force shape mismatches
        if not eval:
            valid_results = [res for res in valid_results if res[1] is not None]

        # Guard against an empty batch (e.g. every DFT task timed out): zip(*[]) would
        # otherwise raise "not enough values to unpack" and crash the whole run.
        if not valid_results:
            print(
                "No valid DFT results in this batch (all calculations failed or timed out); "
                "returning an empty batch.",
                flush=True,
            )
            return [], [], [], []

        conformation_ids, energies, obs, _, initial_energies = zip(*valid_results)

        return obs, energies, initial_energies, conformation_ids

    def wait_tasks(self):
        results = []
        pbar = tqdm(total=len(self.tasks), mininterval=10, desc="DFT calculations")

        # Wait for all active tasks to finish
        while len(self.tasks) > 0:
            done_task_ids = []
            for task_id, task in list(self.tasks.items()):
                # Get result with specific task_id
                result = get_result(
                    self.redis_conn,
                    task_id,
                    self.verbose,
                )
                delta_time = time.time() - task["timestamp"]
                if result is not None:
                    pbar.update(1)
                    done_task_ids.append(task_id)
                    obs = task["obs"]
                    initial_energy = task["initial_energy"]
                    env_step = task["env_step"]
                    conformation_id, _, energy, force, stress = unpack_result(result)
                    if energy is None:
                        print(
                            f"DFT did not converge for molecule with id: {conformation_id}",
                            flush=True,
                        )
                    elif self.atomrefs is not None:
                        # Subtract atomization energy
                        energy = energy - float(self.atomrefs[obs.z].sum())
                    results.append(
                        (
                            conformation_id,
                            energy,
                            force,
                            stress,
                            obs,
                            initial_energy,
                            env_step,
                        )
                    )

                if result is None and delta_time > self.wait_data_timeout:
                    print(
                        f"DFT calculation for {task['redis_task_id']} timed out after {self.wait_data_timeout} seconds",
                        flush=True,
                    )

                    pbar.update(1)
                    done_task_ids.append(task_id)

            # Delete all finished tasks
            for finished_task_id in done_task_ids:
                if finished_task_id in self.tasks:
                    del self.tasks[finished_task_id]

            # Wait for 1 second before checking again
            time.sleep(1)

        pbar.close()
        return results


class DatasetGenuineOracle:
    """Genuine-oracle stub that serves conformations directly from an LMDB dataset.

    Instead of waiting for remote DFT computations, this oracle samples fresh
    conformations from ``basic_env`` whenever data is requested. The number of
    sampled conformations matches the number of tasks submitted through
    ``submit_tasks`` so that queue semantics stay consistent with ``DFTOracle``.
    """

    def __init__(
        self,
        basic_env: BasicEnv,
        sample_with_replacement: bool = False,
        seed: Optional[int] = None,
        verbose: bool = False,
    ):
        self.basic_env = basic_env
        self.sample_with_replacement = sample_with_replacement
        self.verbose = verbose
        self.tasks: List[dict] = []
        self.task_queue_full_flag = False
        rng_seed = seed if seed is not None else getattr(basic_env, "seed", None)
        self.seed = int(rng_seed) if rng_seed is not None else 0
        self.rng = np.random.default_rng(self.seed)
        self.rank = int(getattr(basic_env, "rank", 0))
        self.world_size = max(1, int(getattr(basic_env, "world_size", 1)))
        self.shuffle = bool(getattr(basic_env, "shuffle", False))
        self._epoch = 0
        self._rank_queue: List[int] = []
        self._queue_pos = 0
        self._prepare_next_epoch()

    def submit_tasks(
        self, previous_molecules, conformation_ids, initial_energies, env_steps, indices
    ):
        """Record how many conformations should be sampled later."""
        for i in indices:
            self.tasks.append(
                {
                    "initial_energy": float(initial_energies[i]),
                    "requested_conformation_id": int(conformation_ids[i]),
                    "env_step": int(env_steps[i]),
                }
            )

        if self.verbose and len(indices) > 0:
            print(f"Dataset oracle queued {len(indices)} requests.")

    def wait_tasks(self):
        """Mirror the DFTOracle interface (no asynchronous work is performed)."""
        return list(self.tasks)

    def get_data(self, eval: bool = False):
        """Sample conformations from the dataset to satisfy queued requests."""
        if len(self.tasks) == 0:
            return [], [], [], []

        num_samples = len(self.tasks)
        observations, energies, sampled_ids = self._sample_conformations(num_samples)
        initial_energies = [task["initial_energy"] for task in self.tasks]
        env_steps = [task["env_step"] for task in self.tasks]

        # Attach env_step to each observation Data object
        for obs, env_step in zip(observations, env_steps):
            obs.env_step = torch.tensor([env_step], dtype=torch.long)

        if self.verbose:
            print(f"Dataset oracle served {num_samples} conformations.")

        self.tasks.clear()
        self.task_queue_full_flag = False

        return observations, energies, initial_energies, sampled_ids

    def _sample_conformations(self, num_samples: int):
        candidate_ids = self.basic_env.initial_conformations_ids
        if len(candidate_ids) == 0:
            raise RuntimeError("Dataset oracle cannot sample from an empty dataset.")

        if self.sample_with_replacement:
            sampled_indices = self.rng.choice(
                len(candidate_ids), size=num_samples, replace=True
            )
            sampled_conf_ids = candidate_ids[sampled_indices]
        else:
            sampled_conf_ids = self._pop_unique_conf_ids(num_samples)

        observations = []
        energies = []
        resolved_conf_ids = []
        for conf_id in sampled_conf_ids:
            sample = self.basic_env.reset_single_env(0, int(conf_id))
            if sample is None:
                continue
            obs = sample["obs"].clone()
            if hasattr(obs, "energy") and obs.energy is not None:
                energy_value = float(obs.energy.item())
            else:
                energy_value = None
            observations.append(obs)
            energies.append(energy_value)
            resolved_conf_ids.append(sample["conformation_id"])

        if len(observations) < num_samples:
            raise RuntimeError(
                f"Requested {num_samples} conformations, "
                f"but only sampled {len(observations)}."
            )

        return observations, energies, resolved_conf_ids

    def _pop_unique_conf_ids(self, num_samples: int) -> List[int]:
        selected: List[int] = []
        while len(selected) < num_samples:
            if self._queue_pos >= len(self._rank_queue):
                self._prepare_next_epoch()
            take = min(
                num_samples - len(selected), len(self._rank_queue) - self._queue_pos
            )
            selected.extend(self._rank_queue[self._queue_pos : self._queue_pos + take])
            self._queue_pos += take
        return selected

    def _prepare_next_epoch(self) -> None:
        conf_ids = np.array(self.basic_env.initial_conformations_ids, copy=True)
        if conf_ids.size == 0:
            raise RuntimeError("Dataset oracle cannot sample from an empty dataset.")
        if self.shuffle:
            epoch_seed = self.seed + self._epoch
            np.random.default_rng(epoch_seed).shuffle(conf_ids)
        distributed_ids = self._distributed_slice(conf_ids)
        if distributed_ids.size == 0:
            raise RuntimeError(
                "Not enough conformations to provide non-overlapping samples for "
                f"rank {self.rank} (world_size={self.world_size})."
            )
        self._rank_queue = distributed_ids.tolist()
        self._queue_pos = 0
        self._epoch += 1

    def _distributed_slice(self, conf_ids: np.ndarray) -> np.ndarray:
        # Follow numpy array_split convention to ensure near-equal shards.
        splits = np.array_split(conf_ids, self.world_size)
        index = min(self.rank, len(splits) - 1)
        return splits[index]
