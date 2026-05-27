"""Diversity-based configuration selection using Farthest Point Sampling (FPS).

This module provides utilities to represent each molecule as a fixed-length
latent vector (the mean of per-atom embeddings from the message-passing layer)
and to greedily select a maximally spread subset of candidates before DFT
computation.

Integration points
------------------
- ``compute_molecule_embeddings`` is called on the replay buffer during each
  CatBoost retraining step and on candidate conformations just before DFT
  submission.
- ``DiversitySelector`` wraps any genuine oracle and transparently inserts the
  diversity-selection step between candidate accumulation and DFT submission.
  It implements the same interface as ``DFTOracle`` / ``DatasetGenuineOracle``
  so that ``collect_new_conformations`` and ``OptimizationWrapper`` require
  **no changes**.

Usage
-----
Set ``catboost.diversity_pool_size`` (N) in the catboost config group.
M is taken from ``num_training_episodes_per_update``.  When N is not set
(null) or N <= M the ``DiversitySelector`` is bypassed entirely and the
pipeline runs unchanged.

Model requirements
------------------
The embedding extraction reads ``actor.nnp.atom_embeddings`` which is set
during the forward pass of ``DimeNetPlusPlusWrap``.  For other model
architectures (PaiNN, GemNetOC) the model's ``forward`` must similarly store a
``(total_atoms, emb_dim)`` tensor in that attribute.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch_geometric.data import Batch, Data

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_molecule_embeddings(
    actor: torch.nn.Module,
    data_list: List[Data],
    device: str = "cuda:0",
    batch_size: int = 64,
) -> np.ndarray:
    """Compute fixed-length molecule embeddings by mean-pooling atom latents.

    Runs a forward pass through *actor* in mini-batches, reads per-atom
    embeddings from ``actor.nnp.atom_embeddings`` (set inside the NNP's
    ``forward``), and averages them per molecule to produce one vector of
    shape ``(emb_dim,)`` per molecule.

    Parameters
    ----------
    actor:
        The online NNP actor (must have a ``.nnp`` attribute whose forward
        populates ``.atom_embeddings``).
    data_list:
        List of PyG ``Data`` objects (one per molecule).
    device:
        CUDA device string, e.g. ``"cuda:0"``.
    batch_size:
        Number of molecules per inference batch.

    Returns
    -------
    np.ndarray of shape ``(len(data_list), emb_dim)``.
    """
    if not data_list:
        return np.empty((0, 0), dtype=np.float32)

    was_training = actor.training
    actor.eval()

    all_embeddings: List[np.ndarray] = []

    for start in range(0, len(data_list), batch_size):
        chunk = data_list[start : start + batch_size]
        batch = Batch.from_data_list(chunk).to(device)

        # Forward pass — populates actor.nnp.atom_embeddings as a side effect.
        actor(batch)

        # Per-atom embeddings: (total_atoms, emb_dim)
        atom_emb = actor.nnp.atom_embeddings.detach().float().cpu()
        batch_idx = batch.batch.cpu()  # (total_atoms,)

        n_mols = int(batch_idx.max().item()) + 1
        emb_dim = atom_emb.shape[1]

        # Mean-pool: mol_emb[i] = mean of atom_emb rows belonging to molecule i
        mol_emb = torch.zeros(n_mols, emb_dim, dtype=torch.float32)
        counts = torch.zeros(n_mols, dtype=torch.float32)

        mol_emb.scatter_add_(
            0,
            batch_idx.unsqueeze(1).expand(-1, emb_dim),
            atom_emb,
        )
        counts.scatter_add_(
            0, batch_idx, torch.ones(batch_idx.shape[0], dtype=torch.float32)
        )
        mol_emb /= counts.unsqueeze(1).clamp(min=1.0)

        all_embeddings.append(mol_emb.numpy())

    if was_training:
        actor.train()

    return np.concatenate(all_embeddings, axis=0)


# ---------------------------------------------------------------------------
# Farthest Point Sampling
# ---------------------------------------------------------------------------


def farthest_point_sampling(
    candidate_embeddings: np.ndarray,
    seed_embeddings: Optional[np.ndarray],
    n_select: int,
) -> List[int]:
    """Greedy Farthest Point Sampling (FPS) over candidates.

    At each step, the candidate whose *minimum* Euclidean distance to the
    already-selected set (seeds + previously chosen candidates) is maximised is
    added to the selection.  This produces a well-spread subset of the
    candidate pool.

    Parameters
    ----------
    candidate_embeddings:
        ``(N, D)`` float array of candidate molecule embeddings.
    seed_embeddings:
        ``(K, D)`` float array of "already selected" embeddings (e.g. replay
        buffer molecules).  Pass ``None`` or an empty array to start from
        scratch.
    n_select:
        Number of candidates to select (M).  If M >= N all candidates are
        returned.

    Returns
    -------
    List of integer indices into *candidate_embeddings* of length ≤ M.
    """
    n_candidates = candidate_embeddings.shape[0]

    if n_select >= n_candidates:
        return list(range(n_candidates))

    # ---- Initialise min-distances from each candidate to the seed set ----
    has_seeds = (
        seed_embeddings is not None
        and isinstance(seed_embeddings, np.ndarray)
        and seed_embeddings.ndim == 2
        and seed_embeddings.shape[0] > 0
    )

    if has_seeds:
        # (N, K) matrix of squared-distances; take row-wise min then sqrt
        # Compute in float32 to save memory for large seed sets.
        cands = candidate_embeddings.astype(np.float32)
        seeds = seed_embeddings.astype(np.float32)

        # Chunked computation to avoid OOM for very large seed sets
        chunk = 1024
        min_dists = np.full(n_candidates, np.inf, dtype=np.float32)
        for s_start in range(0, seeds.shape[0], chunk):
            s_chunk = seeds[s_start : s_start + chunk]
            # (N, chunk)
            diffs = cands[:, None, :] - s_chunk[None, :, :]
            sq_dists = (diffs ** 2).sum(axis=2)
            min_dists = np.minimum(min_dists, sq_dists.min(axis=1))
        # Convert squared distances to Euclidean
        min_dists = np.sqrt(min_dists)
    else:
        # No seeds — start with infinite distances so the first pick is arbitrary
        min_dists = np.full(n_candidates, np.inf, dtype=np.float32)

    selected: List[int] = []

    for _ in range(n_select):
        # Pick the candidate farthest from the current selection
        idx = int(np.argmax(min_dists))
        selected.append(idx)

        # Update min-distances with the newly selected point
        diff = candidate_embeddings.astype(np.float32) - candidate_embeddings[idx].astype(np.float32)
        dists_to_new = np.sqrt((diff ** 2).sum(axis=1))
        min_dists = np.minimum(min_dists, dists_to_new)

        # Mark as already selected so it is never picked again
        min_dists[idx] = -1.0

    return selected


# ---------------------------------------------------------------------------
# DiversitySelector — genuine-oracle wrapper
# ---------------------------------------------------------------------------


class DiversitySelector:
    """Genuine-oracle wrapper that defers DFT until after diversity selection.

    Implements the same interface as ``DFTOracle`` and
    ``DatasetGenuineOracle`` so it can be passed directly to
    ``collect_new_conformations`` and ``OptimizationWrapper.step``.

    Lifecycle (one iteration)
    -------------------------
    1. ``collect_new_conformations`` calls ``env.step`` repeatedly.
    2. ``env.step`` calls ``self.submit_tasks`` when the surrogate oracle flags
       a conformation as uncertain enough — candidates accumulate in
       ``self._candidates``.  ``self.tasks`` is kept empty so the env's
       standard ``len(tasks) >= local_dft_capacity`` check never fires early;
       instead the env checks ``genuine_oracle.task_queue_full_flag``.
    3. Once ``pool_size`` candidates have been gathered,
       ``self.task_queue_full_flag`` is set to True and collection stops.
    4. ``collect_new_conformations`` calls ``self.get_data()`` once.
    5. ``get_data`` computes embeddings for all N candidates, runs FPS to pick
       M (= ``select_size``), submits only those M to the real genuine oracle,
  and returns the DFT results.  The mean Euclidean distance of the M
  selected molecules to the nearest seed molecule (typically train+replay)
  is stored in
       ``self.last_avg_dist_to_replay`` for downstream logging.
    """

    def __init__(
        self,
        genuine_oracle,
        actor: torch.nn.Module,
        pool_size: int,
        select_size: int,
        replay_embeddings: Optional[np.ndarray] = None,
        device: str = "cuda:0",
        embed_batch_size: int = 64,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        """
        Parameters
        ----------
        genuine_oracle:
            The underlying oracle (``DFTOracle`` or ``DatasetGenuineOracle``)
            that performs the actual DFT / dataset lookup.
        actor:
            Online NNP actor used to compute molecule embeddings.
        pool_size:
            **Global** maximum number of candidates to accumulate before FPS
            (N).  Each rank collects ``pool_size // world_size`` candidates.
        select_size:
            **Global** number of candidates to submit for DFT after FPS (M).
            In practice this equals ``cfg.num_training_episodes_per_update``
            and is passed in from ``pipelines.py``; it is not a separate
            top-level config key.  Each rank selects
            ``select_size // world_size`` via FPS.
        replay_embeddings:
            Pre-computed seed embeddings (train+replay by default), used as
            the FPS seed set.  Computed in ``retrain_catboost_step``.
        device:
            CUDA device for embedding inference.
        embed_batch_size:
            Mini-batch size for embedding forward passes.
        rank:
            Local rank (DDP).  Used to compute per-rank pool/select sizes.
        world_size:
            Total number of DDP ranks.
        """
        self.genuine_oracle = genuine_oracle
        self.actor = actor
        self.pool_size = pool_size          # global N (kept for OptimizationWrapper)
        self.select_size = select_size      # global M
        self.replay_embeddings = replay_embeddings
        self.device = device
        self.embed_batch_size = embed_batch_size
        self.rank = rank
        self.world_size = max(1, world_size)

        # Per-rank pool & select sizes (distribute remainder to lowest ranks)
        base_pool = self.pool_size // self.world_size
        rem_pool = self.pool_size % self.world_size
        self.local_pool_size = base_pool + (1 if self.rank < rem_pool else 0)

        base_sel = self.select_size // self.world_size
        rem_sel = self.select_size % self.world_size
        self.local_select_size = base_sel + (1 if self.rank < rem_sel else 0)

        # Candidate buffer — populated by submit_tasks
        self._candidates: List[Dict] = []

        # ``tasks`` is intentionally kept empty.  Queue fullness is signalled
        # exclusively via ``task_queue_full_flag`` (checked by the modified
        # OptimizationWrapper).  This lets the env's local_dft_capacity remain
        # set to num_training_episodes_per_update (M) without accidentally
        # cutting collection short before N candidates are gathered.
        self.tasks: Dict = {}
        self.task_queue_full_flag: bool = False

        # Set by get_data(); logged to wandb in pipelines.py.
        self.last_avg_dist_to_replay: Optional[float] = None
        self.last_collected_count: int = 0
        self.last_topn_count: int = 0
        self.last_selected_count: int = 0

    # ------------------------------------------------------------------
    # Oracle interface
    # ------------------------------------------------------------------

    def submit_tasks(
        self,
        previous_molecules,
        conformation_ids,
        initial_energies,
        env_steps,
        indices,
        uncertainty_scores=None,
    ) -> None:
        """Accumulate candidate conformations (no DFT submission yet)."""
        if uncertainty_scores is None:
            uncertainty_scores = [None] * len(indices)
        for score_pos, i in enumerate(indices):
            score = (
                float(uncertainty_scores[score_pos])
                if uncertainty_scores[score_pos] is not None
                else None
            )
            self._candidates.append(
                {
                    "mol": previous_molecules[i].clone(),
                    "conformation_id": conformation_ids[i],
                    "initial_energy": initial_energies[i],
                    "env_step": env_steps[i],
                    "uncertainty_score": score,
                }
            )

        if len(self._candidates) >= self.local_pool_size:
            self.task_queue_full_flag = True

    def get_data(self, eval: bool = False) -> Tuple:
        """Run global FPS across all ranks, submit selected candidates, return results.

        Steps
        -----
        1. Compute molecule-level embeddings for all local candidates.
        2. Gather all embeddings to rank 0 (DDP) and run global FPS using
           ``replay_embeddings`` as seed to select the *global* ``select_size``.
        3. Broadcast per-rank selected local indices back to all ranks.
        4. Compute and broadcast ``last_avg_dist_to_replay`` from rank 0.
        5. Submit only the selected candidates on each rank to ``self.genuine_oracle``.
        6. Call ``self.genuine_oracle.get_data()`` and return its results.
        """
        n_candidates = len(self._candidates)
        self.last_collected_count = int(n_candidates)

        if n_candidates == 0:
            self.last_avg_dist_to_replay = None
            self.last_topn_count = 0
            self.last_selected_count = 0
            return [], [], [], []

        logger.info(
            "DiversitySelector (rank %d): %d local candidates before global FPS",
            self.rank,
            n_candidates,
        )

        local_scores = np.array(
            [
                float(c["uncertainty_score"])
                if c.get("uncertainty_score") is not None
                else -np.inf
                for c in self._candidates
            ],
            dtype=np.float32,
        )

        # Single-process case: top-N by uncertainty, then FPS-to-M.
        if not dist.is_initialized() or self.world_size == 1:
            n_pool = min(self.pool_size, n_candidates)
            if n_pool <= 0:
                topn_indices = []
            else:
                topn_indices = (
                    np.argsort(local_scores)[-n_pool:][::-1].astype(int).tolist()
                )
            self.last_topn_count = len(topn_indices)

            if len(topn_indices) == 0:
                selected_indices = []
                topn_embeddings = np.empty((0, 0), dtype=np.float32)
            else:
                topn_mols = [self._candidates[i]["mol"] for i in topn_indices]
                topn_embeddings = compute_molecule_embeddings(
                    self.actor,
                    topn_mols,
                    device=self.device,
                    batch_size=self.embed_batch_size,
                )
                n_select = min(self.select_size, len(topn_indices))
                if len(topn_indices) <= n_select:
                    selected_topn_pos = list(range(len(topn_indices)))
                else:
                    selected_topn_pos = farthest_point_sampling(
                        topn_embeddings,
                        self.replay_embeddings,
                        n_select=n_select,
                    )
                selected_indices = [topn_indices[i] for i in selected_topn_pos]
            self.last_selected_count = len(selected_indices)

            self.last_avg_dist_to_replay = self._avg_dist_to_replay(
                topn_embeddings,
                selected_topn_pos if len(topn_indices) > 0 else [],
            )

            logger.info(
                "DiversitySelector (rank %d): topN=%d, submitting %d / %d candidates for DFT "
                "(avg dist to replay: %s)",
                self.rank,
                len(topn_indices),
                len(selected_indices),
                n_candidates,
                f"{self.last_avg_dist_to_replay:.4f}"
                if self.last_avg_dist_to_replay is not None
                else "n/a",
            )

            for idx in selected_indices:
                c = self._candidates[idx]
                self.genuine_oracle.submit_tasks(
                    previous_molecules=[c["mol"]],
                    conformation_ids=[c["conformation_id"]],
                    initial_energies=[c["initial_energy"]],
                    env_steps=[c["env_step"]],
                    indices=[0],
                )

            self._candidates.clear()
            self.task_queue_full_flag = False
            return self.genuine_oracle.get_data(eval=eval)

        # ---------------- DDP path: global top-N then global FPS on rank 0 ----------------
        world_size = dist.get_world_size()
        rank = dist.get_rank()

        local_meta = [(rank, i) for i in range(n_candidates)]

        gathered_scores: list[list[np.ndarray]] = [None] * world_size
        gathered_meta: list[list[tuple[int, int]]] = [None] * world_size

        dist.all_gather_object(gathered_scores, [local_scores])
        dist.all_gather_object(gathered_meta, [local_meta])

        global_topn_meta: list[tuple[int, int]]
        if rank == 0:
            flat_scores: list[float] = []
            flat_meta: list[tuple[int, int]] = []
            for scores_list, meta_list in zip(gathered_scores, gathered_meta):
                if not scores_list:
                    continue
                scores = scores_list[0]
                metas = meta_list[0]
                if len(scores) == 0:
                    continue
                flat_scores.extend(scores.tolist())
                flat_meta.extend(metas)
            if len(flat_meta) == 0:
                global_topn_meta = []
            else:
                n_pool_global = min(self.pool_size, len(flat_meta))
                order = np.argsort(np.asarray(flat_scores, dtype=np.float32))
                keep = order[-n_pool_global:][::-1]
                global_topn_meta = [flat_meta[int(i)] for i in keep]
        else:
            global_topn_meta = []

        topn_list = [global_topn_meta]
        dist.broadcast_object_list(topn_list, src=0)
        global_topn_meta = topn_list[0]

        local_topn_indices = [local_idx for r, local_idx in global_topn_meta if r == rank]
        if len(local_topn_indices) > 0:
            local_topn_mols = [self._candidates[i]["mol"] for i in local_topn_indices]
            local_topn_embeddings = compute_molecule_embeddings(
                self.actor,
                local_topn_mols,
                device=self.device,
                batch_size=self.embed_batch_size,
            )
            local_topn_meta = [(rank, i) for i in local_topn_indices]
        else:
            local_topn_embeddings = np.empty((0, 0), dtype=np.float32)
            local_topn_meta = []

        gathered_topn_embeddings: list[list[np.ndarray]] = [None] * world_size
        gathered_topn_meta: list[list[tuple[int, int]]] = [None] * world_size
        dist.all_gather_object(gathered_topn_embeddings, [local_topn_embeddings])
        dist.all_gather_object(gathered_topn_meta, [local_topn_meta])

        global_selected_meta: list[tuple[int, int]]
        global_avg_dist: Optional[float]

        if rank == 0:
            flat_embs: list[np.ndarray] = []
            flat_meta_topn: list[tuple[int, int]] = []
            for embs_list, meta_list in zip(gathered_topn_embeddings, gathered_topn_meta):
                if not embs_list:
                    continue
                embs = embs_list[0]
                if embs.shape[0] == 0:
                    continue
                flat_embs.append(embs)
                flat_meta_topn.extend(meta_list[0])

            if flat_embs:
                candidate_embeddings_global = np.concatenate(flat_embs, axis=0)
            else:
                candidate_embeddings_global = np.empty((0, 0), dtype=np.float32)

            n_topn_global = candidate_embeddings_global.shape[0]
            n_select_global = min(self.select_size, n_topn_global)

            if n_topn_global == 0 or n_select_global == 0:
                global_selected_meta = []
                global_avg_dist = None
            else:
                if n_topn_global <= n_select_global:
                    selected_global_indices = list(range(n_topn_global))
                else:
                    selected_global_indices = farthest_point_sampling(
                        candidate_embeddings_global,
                        self.replay_embeddings,
                        n_select=n_select_global,
                    )

                global_selected_meta = [
                    flat_meta_topn[i] for i in selected_global_indices
                ]
                # Compute global diversity metric on rank 0.
                global_avg_dist = self._avg_dist_to_replay(
                    candidate_embeddings_global, selected_global_indices
                )

            logger.info(
                "DiversitySelector (rank 0): global topN=%d, FPS selected %d / %d candidates "
                "(avg dist to replay: %s)",
                len(global_topn_meta),
                len(global_selected_meta),
                n_topn_global if "n_topn_global" in locals() else 0,
                f"{global_avg_dist:.4f}" if global_avg_dist is not None else "n/a",
            )
        else:
            global_selected_meta = []
            global_avg_dist = None

        # Broadcast selected (rank, local_idx) pairs and global_avg_dist to all ranks.
        obj_list = [global_selected_meta, global_avg_dist]
        dist.broadcast_object_list(obj_list, src=0)
        global_selected_meta, global_avg_dist = obj_list

        # Per-rank selection: filter by our rank and collect local indices.
        selected_indices = [local_idx for r, local_idx in global_selected_meta if r == rank]
        self.last_topn_count = len(local_topn_indices)
        self.last_selected_count = len(selected_indices)

        self.last_avg_dist_to_replay = global_avg_dist

        logger.info(
            "DiversitySelector (rank %d): submitting %d / %d local candidates for DFT",
            self.rank,
            len(selected_indices),
            n_candidates,
        )

        for idx in selected_indices:
            if 0 <= idx < len(self._candidates):
                c = self._candidates[idx]
                self.genuine_oracle.submit_tasks(
                    previous_molecules=[c["mol"]],
                    conformation_ids=[c["conformation_id"]],
                    initial_energies=[c["initial_energy"]],
                    env_steps=[c["env_step"]],
                    indices=[0],
                )

        self._candidates.clear()
        self.task_queue_full_flag = False

        return self.genuine_oracle.get_data(eval=eval)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _avg_dist_to_replay(
        self,
        candidate_embeddings: np.ndarray,
        selected_indices: List[int],
    ) -> Optional[float]:
        """Mean Euclidean distance from selected candidates to nearest seed entry.

        Returns ``None`` when there are no replay embeddings to compare against.
        """
        if (
            self.replay_embeddings is None
            or len(self.replay_embeddings) == 0
            or len(selected_indices) == 0
        ):
            return None

        selected_embs = candidate_embeddings[selected_indices].astype(np.float32)
        replay_embs = self.replay_embeddings.astype(np.float32)

        # For each selected molecule, find the distance to the nearest
        # seed molecule.
        min_dists: List[float] = []
        for emb in selected_embs:
            diffs = replay_embs - emb[np.newaxis, :]          # (R, D)
            dists = np.sqrt((diffs ** 2).sum(axis=1))          # (R,)
            min_dists.append(float(dists.min()))

        return float(np.mean(min_dists))
