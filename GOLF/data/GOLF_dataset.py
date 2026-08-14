import math
import zlib
from typing import Iterator, List, Optional

import numpy as np
import orjson
import torch
import torch.distributed as dist
from torch import Tensor
from torch.utils.data import IterableDataset
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter

from GOLF.env import BasicEnv

NORM_THRESHOLD = 1.0


class ReplayBuffer:
    """
    A replay buffer for storing and sampling conformations.
    Handles adding new samples (and synchronizing them across ranks)
    as well as providing samples for training.
    """

    def __init__(
        self,
        max_total_conformations: int,
        filter_forces_by_norm: bool,
        rank: int,
        force_norm_threshold: float = NORM_THRESHOLD,
    ):
        self.max_total_conformations = max_total_conformations
        self.filter_forces_by_norm = filter_forces_by_norm
        self.rank = rank
        # Dimensional: the default 1.0 is Hartree/Angstrom, from the molecular
        # pipeline. The materials pipeline works in eV/Angstrom, where the same
        # physical cut is ~27x larger; leaving it at 1.0 there rejects every
        # conformation the active-learning loop collects and the buffer stays
        # empty.
        self.force_norm_threshold = force_norm_threshold

        self.ptr = 0
        self.size = 0
        self.buffer_full = False

        # Buffers for storing
        self.states: List[Optional[Data]] = [None] * self.max_total_conformations

    def is_full(self) -> bool:
        return self.buffer_full

    def add_samples(self, states: List[Data]) -> List[int]:
        """
        Add new samples to the buffer.
        Only rank 0 performs the addition, and then the new indices are synchronized across ranks.
        Returns the list of indices that were updated.
        """
        new_indices = []
        if self.rank == 0:
            # Optionally filter based on force norm.
            if self.filter_forces_by_norm:
                force_norms = torch.tensor(
                    [torch.linalg.norm(data.forces) for data in states]
                )
                indices = torch.where(force_norms < self.force_norm_threshold)[
                    0
                ].tolist()
                if states and not indices:
                    # Silently dropping the whole batch shows up much later as
                    # "Cannot sample from empty buffer", with nothing pointing
                    # back to here.
                    print(
                        f"ReplayBuffer: all {len(states)} conformations rejected by "
                        f"force_norm_threshold={self.force_norm_threshold} "
                        f"(norms {force_norms.min():.3f}..{force_norms.max():.3f}). "
                        "Check that the threshold matches the pipeline's force units.",
                        flush=True,
                    )
            else:
                indices = list(range(len(states)))

            for idx in indices:
                self.states[self.ptr] = states[idx]
                new_indices.append(self.ptr)
                self.ptr = (self.ptr + 1) % self.max_total_conformations
                self.size = min(self.size + 1, self.max_total_conformations)
            self.buffer_full = self.size >= self.max_total_conformations
        return new_indices

    def synchronize_new_samples(self, new_indices: List[int]) -> None:
        """
        Synchronize the new samples added on rank 0 with all other processes.
        """
        # Step 1: Broadcast the number of new samples.
        num_new_states = (
            torch.tensor(
                [len(new_indices)], dtype=torch.long, device=f"cuda:{self.rank}"
            )
            if self.rank == 0
            else torch.zeros(1, dtype=torch.long, device=f"cuda:{self.rank}")
        )
        dist.broadcast(num_new_states, src=0)

        if num_new_states.item() == 0:
            return  # Nothing to synchronize.

        # Step 2: Broadcast the list of new indices.
        new_indices = new_indices if self.rank == 0 else [None] * num_new_states.item()
        dist.broadcast_object_list(new_indices, src=0)

        # Step 3: Pack and broadcast new samples.
        if self.rank == 0:
            new_samples = [self.states[idx] for idx in new_indices]
        else:
            new_samples = [None] * num_new_states.item()

        dist.broadcast_object_list(new_samples, src=0)

        # Step 4: On non-master processes, update local buffers.
        if self.rank != 0:
            for data, idx in zip(new_samples, new_indices):
                self.states[idx] = data
                self.ptr = (self.ptr + 1) % self.max_total_conformations
                self.size = min(self.size + 1, self.max_total_conformations)
            self.buffer_full = self.size >= self.max_total_conformations
            print(
                f"[Rank {self.rank}] Buffer updated: size={self.size}, ptr={self.ptr}, buffer_full={self.buffer_full}"
            )

    def sample(self, indices: np.ndarray) -> List[Data]:
        return [self.states[i] for i in indices]


class GOLFDataset(IterableDataset):
    def __init__(
        self,
        env: BasicEnv,
        replay_buffer: ReplayBuffer,
        batch_size: int,
        rank: int,
        world_size: int,
        subtract_atomization_energy: bool = False,
        shuffle: bool = True,
        seed: int = 42,
        number_of_base_dataset_samples: Optional[int] = None,
        replay_buffer_sample_pct: float = 1.0,
        fixed_total_samples: Optional[int] = None,
    ):
        super().__init__()
        self.env = env
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size
        self.subtract_atomization_energy = subtract_atomization_energy
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.seed = seed
        # If set, limits how many base (environment) samples are drawn per epoch (global count across all ranks).
        self.number_of_base_dataset_samples = number_of_base_dataset_samples
        # Percentage of number_of_base_dataset_samples to sample from replay buffer (with repetition).
        # Total samples per epoch = (1 + pct) * number_of_base_dataset_samples
        # E.g., pct=0.5 means N from env + 0.5N from buffer = 1.5N total
        self.replay_buffer_sample_pct = replay_buffer_sample_pct
        # Fixed-total mode: when set, the total number of training samples per epoch
        # is always exactly this value. Buffer samples replace env samples:
        #   buffer_count = min(replay_buffer.size, fixed_total_samples)
        #   env_count = fixed_total_samples - buffer_count
        self.fixed_total_samples = fixed_total_samples
        if self.number_of_base_dataset_samples is not None:
            env_length = self.env.get_db_length()
            if self.number_of_base_dataset_samples > env_length:
                raise ValueError(
                    "number_of_base_dataset_samples ({}) exceeds base dataset size ({})".format(
                        self.number_of_base_dataset_samples, env_length
                    )
                )

        if subtract_atomization_energy:
            self.atomrefs = self._load_atomrefs()
            if self.atomrefs is None:
                raise ValueError(
                    "Atomization energy subtraction enabled but atomrefs not available"
                )
        else:
            self.atomrefs = None

        # Epoch counter for deterministic shuffling.
        self._current_epoch = 0

    @property
    def buffer_full(self) -> bool:
        return self.replay_buffer.is_full()

    @property
    def _base_sample_count(self) -> int:
        """Number of base dataset samples per epoch (global, before sharding)."""
        return self.number_of_base_dataset_samples or self.env.get_db_length()

    @property
    def _effective_env_count(self) -> int:
        """Number of env (LMDB) samples per epoch in fixed-total mode."""
        if self.fixed_total_samples is not None:
            buffer_count = min(self.replay_buffer.size, self.fixed_total_samples)
            return self.fixed_total_samples - buffer_count
        return self._base_sample_count

    @property
    def _effective_buffer_count(self) -> int:
        """Number of buffer samples per epoch in fixed-total mode."""
        if self.fixed_total_samples is not None:
            return min(self.replay_buffer.size, self.fixed_total_samples)
        return int(self._base_sample_count * self.replay_buffer_sample_pct)

    def _load_atomrefs(self) -> Optional[Tensor]:
        # Only the raw-LMDB envs store an "atomrefs" key; the aselmdb-backed env
        # has no txn at all.
        if getattr(self.env, "txn", None) is None:
            return None
        atomrefs_data = self.env.txn.get("atomrefs".encode("ascii"))
        if not atomrefs_data:
            return None
        atomrefs = orjson.loads(zlib.decompress(atomrefs_data))
        return torch.tensor(atomrefs["energy"])

    def _shuffle_indices(
        self,
        dataset_length: int,
        epoch: int,
        shuffle: bool = True,
        drop_last: bool = True,
    ):
        # Mostly borrowed from torch.utils.data.distributed.DistributedSampler
        if drop_last and dataset_length % self.world_size != 0:  # type: ignore[arg-type]
            # Split to nearest available length that is evenly divisible.
            # This is to ensure each rank receives the same amount of data when
            # using this Sampler.
            num_samples = math.ceil(
                (dataset_length - self.world_size) / self.world_size  # type: ignore[arg-type]
            )
        else:
            num_samples = math.ceil(dataset_length / self.world_size)

        total_size = num_samples * self.world_size
        if shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + epoch)
            indices = torch.randperm(dataset_length, generator=g).tolist()
        else:
            indices = list(range(dataset_length))

        if not drop_last:
            # add extra samples to make it evenly divisible
            padding_size = total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size / len(indices)))[
                    :padding_size
                ]
        else:
            # remove tail of data to make it evenly divisible.
            indices = indices[:total_size]
        assert len(indices) == total_size

        # subsample
        indices = indices[self.rank : total_size : self.world_size]
        assert len(indices) == num_samples

        return indices

    def add_samples(self, states: List[Data]) -> List[int]:
        """Add new samples to the replay buffer. Returns indices of added samples."""
        print(f"[Rank {self.rank}] Adding {len(states)} new samples to replay buffer")
        new_indices = self.replay_buffer.add_samples(states)
        print(f"[Rank {self.rank}] Samples added at indices: {new_indices}")
        return new_indices

    def synchronize_new_samples(self, new_indices: List[int]) -> None:
        self.replay_buffer.synchronize_new_samples(new_indices)

    def _get_env_indices(self) -> np.ndarray:
        """Get LMDB indices for this rank's env samples (1-based)."""
        env_length = self.env.get_db_length()
        n_samples = self._effective_env_count

        if n_samples == 0:
            return np.array([], dtype=np.int64)

        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self._current_epoch)
            global_perm = torch.randperm(env_length, generator=g).numpy()
            subset = global_perm[:n_samples]
        else:
            subset = np.arange(n_samples)

        rank_positions = self._shuffle_indices(
            n_samples, self._current_epoch, self.shuffle, drop_last=True
        )
        return subset[rank_positions] + 1  # 1-based LMDB indices

    def _get_buffer_indices(self) -> np.ndarray:
        """Get buffer indices for this rank's buffer samples."""
        total_size = self._effective_buffer_count
        if total_size == 0 or self.replay_buffer.size == 0:
            return np.array([], dtype=np.int64)

        permutation = self._shuffle_indices(
            total_size, self._current_epoch, self.shuffle, drop_last=True
        )
        num_repeats = math.ceil(total_size / self.replay_buffer.size)
        all_indices = np.tile(np.arange(self.replay_buffer.size), num_repeats)
        return all_indices[permutation]

    def _fetch_env_samples(self, lmdb_indices: np.ndarray) -> List[Data]:
        """Fetch samples from environment by LMDB indices."""
        env_indices = np.arange(len(lmdb_indices))
        self.env.reset(env_indices=env_indices, lmdb_indices=lmdb_indices)
        return [self.env.molecules[i].clone() for i in env_indices]

    def _fetch_buffer_samples(self, buffer_indices: np.ndarray) -> List[Data]:
        """Fetch samples from replay buffer by indices.
        Creates copies without env_step to avoid attribute mismatch when batching
        with env samples (which don't have env_step).
        """
        samples = self.replay_buffer.sample(buffer_indices)
        result = []
        for data in samples:
            # Create new Data with all attributes except env_step
            new_data = Data(
                **{k: v for k, v in data.to_dict().items() if k != "env_step"}
            )
            result.append(new_data)
        return result

    def _prepare_batch(self, states: List[Data]) -> Batch:
        batch = Batch.from_data_list(states)
        if self.atomrefs is not None:
            batch.energy -= scatter(
                self.atomrefs[batch.z], batch.batch, dim_size=batch.num_graphs
            )
        return batch

    def sample_epoch(self) -> Iterator[Batch]:
        """
        Memory-efficient epoch sampling using index-based approach.
        Indices within each source are already shuffled; this method combines
        and optionally shuffles across sources for inter-source mixing.
        """
        # In fixed_total_samples mode the buffer may be empty (all samples from env).
        # In the original (pct-based) mode the buffer must have data.
        if self.fixed_total_samples is None:
            assert self.replay_buffer.size > 0, "Cannot sample from empty buffer"

        # Get indices for both sources (already shuffled within each source)
        env_indices = self._get_env_indices()
        buffer_indices = self._get_buffer_indices()

        n_env = len(env_indices)
        n_buffer = len(buffer_indices)
        total = n_env + n_buffer

        # Combined position array: 0..n_env-1 are env, n_env..total-1 are buffer
        # Shuffle to mix env and buffer samples across batches
        positions = np.arange(total, dtype=np.int64)
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self._current_epoch)
            perm = torch.randperm(total, generator=g).numpy()
            positions = positions[perm]

        # Yield batches, fetching data on-demand
        for start in range(0, total, self.batch_size):
            batch_positions = positions[start : start + self.batch_size]
            if len(batch_positions) == 0:
                continue

            # Separate env and buffer positions, tracking original order in batch
            env_batch_info = []  # (batch_idx, env_array_idx)
            buffer_batch_info = []  # (batch_idx, buffer_array_idx)

            for batch_idx, pos in enumerate(batch_positions):
                if pos < n_env:
                    env_batch_info.append((batch_idx, pos))
                else:
                    buffer_batch_info.append((batch_idx, pos - n_env))

            # Initialize samples array
            samples: List[Optional[Data]] = [None] * len(batch_positions)

            # Fetch env samples in batch (efficient: single env.reset call)
            if env_batch_info:
                env_array_indices = np.array([info[1] for info in env_batch_info])
                lmdb_indices = env_indices[env_array_indices]
                env_samples = self._fetch_env_samples(lmdb_indices)
                for (batch_idx, _), sample in zip(env_batch_info, env_samples):
                    samples[batch_idx] = sample

            # Fetch buffer samples
            if buffer_batch_info:
                buffer_array_indices = np.array([info[1] for info in buffer_batch_info])
                buf_indices = buffer_indices[buffer_array_indices]
                buffer_samples = self._fetch_buffer_samples(buf_indices)
                for (batch_idx, _), sample in zip(buffer_batch_info, buffer_samples):
                    samples[batch_idx] = sample

            yield self._prepare_batch(samples)

    def save(self, file_path: str) -> None:
        buffer = self.replay_buffer
        save_data = {
            "ptr": buffer.ptr,
            "size": buffer.size,
            "states": buffer.states,
        }
        torch.save(save_data, file_path)

    def load(self, file_path: str) -> None:
        checkpoint = torch.load(file_path)

        # Restore buffer properties
        self.replay_buffer.ptr = checkpoint["ptr"]
        self.replay_buffer.size = checkpoint["size"]
        self.replay_buffer.states = checkpoint["states"]
        self.replay_buffer.buffer_full = (
            self.replay_buffer.size >= self.replay_buffer.max_total_conformations
        )

    def __len__(self) -> int:
        # Each rank sees its shard, so calculate based on per-rank samples
        env_count = self._effective_env_count
        buffer_count = self._effective_buffer_count

        env_per_rank = math.ceil(env_count / self.world_size) if env_count > 0 else 0
        buffer_per_rank = (
            math.ceil(buffer_count / self.world_size) if buffer_count > 0 else 0
        )
        total_per_rank = env_per_rank + buffer_per_rank
        return math.ceil(total_per_rank / self.batch_size)

    def __iter__(self) -> Iterator[Batch]:
        """
        Each call to __iter__ begins a new epoch.
        The epoch counter is incremented so that the global permutation changes deterministically.
        """
        self._current_epoch += 1
        return self.sample_epoch()
