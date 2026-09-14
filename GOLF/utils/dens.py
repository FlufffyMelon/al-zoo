"""DeNS (Denoising Non-Equilibrium Structures): the training-time corruption.

A port of ``add_gaussian_noise_to_position`` from upstream equiformer_v3
(experimental/trainers/equiformer_v3_dens_trainer.py), restricted to the options
its MPTrj recipe actually sets -- ``prob``, ``std``, ``corrupt_ratio``,
``strict_max_ratio`` and the loss coefficient. The rest (``min_num_atoms``,
``max_force_norm``, ``max_stress_norm``, ``max_mean_force_norm``,
``early_epochs``, a linearly decaying coefficient, noise-std schedules) is not
ported; add it when a config needs it rather than carrying untested branches.

The model side -- the force encoding and the denoising head -- lives in
``GOLF.models.equiformer_v3_mve.EquiformerV3MVE`` (``use_dens=True``). The loss
side lives in ``GOLF.train.GOLFTrainer`` (``dens=...``).
"""

import copy
from dataclasses import dataclass
from typing import Optional

import torch
from torch_geometric.data import Batch
from torch_scatter import scatter


@dataclass(frozen=True)
class DeNSParams:
    """DeNS settings. Defaults are upstream's MPTrj recipe.

    Args:
        prob: Probability that a training batch is corrupted at all. Drawn once
            per batch, independently on each rank.
        std: Noise standard deviation, Angstrom. Also the unit the denoising
            target is expressed in: the head predicts ``noise / std``.
        corrupt_ratio: Probability that each atom of a corrupted batch is moved.
        strict_max_ratio: A structure with more than this fraction of its atoms
            corrupted is left clean instead. Must be below 1, which guarantees
            every structure keeps at least one clean atom (see below).
        coefficient: Weight of the denoising error on corrupted atoms in the
            hybrid loss (upstream's ``denoising_pos_coefficient``).
        force_coefficient: Weight of the force error on the *clean* atoms of a
            corrupted batch in the same hybrid loss (upstream's force
            coefficient). On clean batches the trainer's own force loss and
            ``force_loss_coef`` apply instead; see GOLFTrainer._dens_hybrid_loss
            for why corrupted batches are scored differently.
    """

    prob: float = 0.5
    std: float = 0.025
    corrupt_ratio: float = 0.5
    strict_max_ratio: float = 0.75
    coefficient: float = 10.0
    force_coefficient: float = 20.0

    def __post_init__(self) -> None:
        if not 0.0 < self.prob <= 1.0:
            raise ValueError(f"dens.prob must be in (0, 1], got {self.prob}")
        if not self.std > 0.0:
            raise ValueError(f"dens.std must be positive, got {self.std}")
        if not 0.0 < self.corrupt_ratio <= 1.0:
            raise ValueError(
                f"dens.corrupt_ratio must be in (0, 1], got {self.corrupt_ratio}"
            )
        # Upstream allows strict_max_ratio=None. Here it is required and must be
        # below 1: on a corrupted batch the trainer still evaluates its own force
        # loss on the clean atoms (for logging, and because it all-reduces), and
        # a per-structure loss such as NLLLossMVE sizes its output from the
        # structure indices it is given. A structure with every atom corrupted
        # would drop out of that, and a batch with no clean atom would crash it.
        # Below 1, a structure either keeps a clean atom or (if more than the
        # ratio are hit) is left entirely clean.
        if not 0.0 < self.strict_max_ratio < 1.0:
            raise ValueError(
                f"dens.strict_max_ratio must be in (0, 1), got {self.strict_max_ratio}"
            )
        if not self.coefficient >= 0.0:
            raise ValueError(
                f"dens.coefficient must be non-negative, got {self.coefficient}"
            )
        if not self.force_coefficient >= 0.0:
            raise ValueError(
                f"dens.force_coefficient must be non-negative, got {self.force_coefficient}"
            )


def corrupt_batch(
    batch: Batch,
    params: DeNSParams,
    generator: Optional[torch.Generator] = None,
) -> Batch:
    """Return a copy of ``batch`` with Gaussian noise on some atoms' positions.

    The input is never modified. ``copy.copy`` on a PyG Batch shares every
    tensor but gives the copy its own attribute table, so reassigning ``pos``
    on it leaves the original alone at no memory cost. That matters in the AL
    loop, where the batch can come from a replay buffer that must keep the
    clean geometry.

    The copy carries:

    * ``pos`` -- positions with ``noise_vec`` added.
    * ``noise_vec`` -- [N, 3], zero on clean atoms. ``noise_vec / std`` is the
      denoising target.
    * ``noise_mask`` -- [N] bool, the corrupted atoms.
    * ``dens_batch_mask`` -- [B] bool, structures with at least one corrupted
      atom. Their stress label no longer matches the geometry and is excluded
      from the stress loss.
    * ``denoising_pos_forward`` -- whether any atom ended up corrupted. False
      when every structure was excluded, in which case the batch is clean and is
      treated as one.

    Energy and the clean atoms' forces keep their labels, as upstream does, even
    though moving a neighbour shifts both. That mismatch is small for an L2 loss
    and not for a Gaussian NLL -- measured on MPTrj it multiplies the NLL's trunk
    gradient 7.3x -- which is why the trainer scores a corrupted batch with
    upstream's L2 hybrid loss instead (GOLFTrainer._dens_hybrid_loss). The
    stress label is the one upstream drops outright.

    Upstream's ``dens_batch_mask`` is also True for a structure that passed the
    ratio check with zero atoms corrupted, which throws away a perfectly good
    stress label. Here such a structure counts as clean.
    """
    pos = batch.pos
    device = pos.device
    num_atoms = pos.shape[0]
    atom_to_graph = batch.batch
    num_graphs = batch.num_graphs

    # A caller-supplied generator may live on another device than the batch
    # (a CPU generator in tests); draw on its device and move.
    draw_device = generator.device if generator is not None else device
    noise_vec = torch.randn(
        pos.shape, generator=generator, dtype=pos.dtype, device=draw_device
    ).to(device) * params.std
    noise_mask = (
        torch.rand(num_atoms, generator=generator, device=draw_device).to(device)
        < params.corrupt_ratio
    )

    natoms = scatter(
        torch.ones(num_atoms, dtype=pos.dtype, device=device),
        atom_to_graph, dim=0, dim_size=num_graphs, reduce="sum",
    )
    num_corrupted = scatter(
        noise_mask.to(pos.dtype), atom_to_graph, dim=0, dim_size=num_graphs, reduce="sum"
    )
    dens_batch_mask = (num_corrupted <= natoms * params.strict_max_ratio) & (
        num_corrupted > 0
    )

    noise_mask = noise_mask & dens_batch_mask[atom_to_graph]
    noise_vec = noise_vec * noise_mask.unsqueeze(-1).to(pos.dtype)

    corrupted = copy.copy(batch)
    corrupted.pos = pos + noise_vec
    corrupted.noise_vec = noise_vec
    corrupted.noise_mask = noise_mask
    corrupted.dens_batch_mask = dens_batch_mask
    corrupted.denoising_pos_forward = bool(noise_mask.any())
    return corrupted
