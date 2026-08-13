from collections.abc import Sequence
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch_scatter import scatter

from .equiformer_v3 import EquiformerV3_OC


def _to_plain_lists(kwargs: dict) -> dict:
    """Convert sequence kwargs to real ``list`` objects.

    Hydra hands over YAML lists as ``omegaconf.ListConfig``. The backbone asserts
    ``isinstance(resolution_list, list)`` (so3.SO3Grid), which ListConfig fails,
    so every grid-resolution config would blow up at instantiation.
    """
    return {
        key: list(value)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, list))
        else value
        for key, value in kwargs.items()
    }


def _variance_head(in_channels: int) -> nn.Sequential:
    """Per-atom scalar variance head.

    Mirrors the head used by ``DimeNetPlusPlusMVE`` so that the two MVE models
    produce uncertainties on a comparable scale: a Softplus tail keeps the
    variance strictly positive, which ``NLLLossMVE`` relies on.
    """
    hidden = max(in_channels // 2, 1)
    return nn.Sequential(
        nn.Linear(in_channels, in_channels),
        nn.SiLU(),
        nn.Linear(in_channels, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, 1),
        nn.Softplus(),
    )


class EquiformerV3MVE(EquiformerV3_OC):
    """EquiformerV3 with Mean Variance Estimation heads.

    Adapts the fairchem-style EquiformerV3 backbone to the contract expected by
    ``GOLF.GOLF_actor.ActorMVE``, which unpacks a 4-tuple:

        ``(energy, forces, energy_variance, force_variance)``

    Two adaptations are needed on top of the variance heads:

    1. The backbone returns a dict; the actor wants positional outputs.
    2. The backbone reads fairchem field names (``atomic_numbers``, ``natoms``,
       ``pbc``) that GOLF's ``Data`` objects do not carry. ``_prepare_inputs``
       derives them on the transient ``Batch`` handed to the model. It must not
       write to anything that outlives the forward pass: ``DFTOracle.submit_tasks``
       serialises whole ``Data`` dicts, so persisted extra fields would be shipped
       to the DFT workers.
    """

    def __init__(
        self,
        return_energy_variance: bool = False,
        return_force_variance: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**_to_plain_lists(kwargs))

        self.return_energy_variance = return_energy_variance
        self.return_force_variance = return_force_variance

        if self.return_force_variance:
            self.force_variance_nn = _variance_head(self.num_channels)
        if self.return_energy_variance:
            self.energy_variance_nn = _variance_head(self.num_channels)

    def _prepare_inputs(self, data):
        """Add the fairchem-convention fields the backbone expects."""
        # getattr(..., None) rather than hasattr: PyG returns None for some
        # unset keys on Batch instead of raising.
        if getattr(data, "atomic_numbers", None) is None:
            data.atomic_numbers = data.z.long()

        if getattr(data, "natoms", None) is None:
            batch_index = getattr(data, "batch", None)
            if batch_index is not None:
                num_graphs = int(batch_index.max()) + 1
                data.natoms = scatter(
                    torch.ones_like(batch_index), batch_index, dim_size=num_graphs
                )
            else:
                data.natoms = torch.tensor(
                    [data.pos.shape[0]], device=data.pos.device, dtype=torch.long
                )

        batch_size = data.natoms.shape[0]

        # PyG concatenates per-graph attributes along dim 0, so a [3, 3] cell
        # stored on each Data becomes [3 * batch_size, 3] once batched. The
        # backbone (and radius_graph_pbc) want [batch_size, 3, 3].
        cell = getattr(data, "cell", None)
        if cell is not None:
            if cell.dim() == 2 and cell.shape[0] == 3 * batch_size:
                data.cell = cell.view(batch_size, 3, 3)
            elif cell.dim() == 2 and batch_size == 1 and cell.shape == (3, 3):
                data.cell = cell.view(1, 3, 3)
        elif self.use_pbc:
            raise ValueError(
                "use_pbc=True but the batch carries no `cell`. Periodic runs need a "
                "dataset that stores unit cells (see GOLF.env.AseLmdbEnv)."
            )

        pbc = getattr(data, "pbc", None)
        if pbc is None:
            data.pbc = torch.full(
                (batch_size, 3), self.use_pbc, dtype=torch.bool, device=data.pos.device
            )
        elif pbc.dim() == 1:
            data.pbc = pbc.view(1, 3).expand(batch_size, 3)

        return data

    def _predict_variances(self, num_atoms: int, device):
        """Run the variance heads on the per-atom features stashed by the backbone."""
        if self.return_force_variance:
            force_variance = self.force_variance_nn(self.atom_embeddings).squeeze(-1)
        else:
            force_variance = torch.zeros(num_atoms, device=device)

        if self.return_energy_variance:
            energy_variance = self.energy_variance_nn(self.atom_embeddings).squeeze(-1)
        else:
            energy_variance = torch.zeros(num_atoms, device=device)

        return energy_variance, force_variance

    def predict(self, data) -> dict:
        """Full output dict, including stress when the model regresses it.

        ``forward`` has to return the 4-tuple ``ActorMVE`` unpacks, which leaves
        no room for stress. Downstream consumers that need it -- notably ASE
        cell relaxation, where FrechetCellFilter differentiates against the cell
        -- should call this instead.

        Grad is forced on only when forces come from autograd, which needs it
        even under a no_grad() caller. With a direct force head it must NOT be
        forced: the rollout policy deliberately runs the actor inside
        torch.no_grad(), and overriding that builds a full activation graph for
        every L-BFGS step of every structure, which exhausts an 80 GB card.
        nullcontext leaves the caller's mode alone, so training (grad enabled
        ambiently) is unaffected.
        """
        grad_ctx = nullcontext() if self.direct_prediction else torch.enable_grad()
        with grad_ctx:
            return self._predict(data)

    def generate_graph(self, *args, **kwargs):
        """Never hand an edgeless graph to the backbone.

        An L-BFGS trajectory driven by non-conservative direct forces can pull a
        structure apart until nothing is inside the cutoff. The backbone then
        dies deep inside the edge pipeline on ``view(-1)`` over an empty tensor
        -- in edge_rot_mat, radial_function, so2_ops, and so on; patching each
        site in turn is endless.

        Instead, inject a single self-loop at exactly max_radius. The
        polynomial envelope is zero there, so it contributes nothing physical,
        but every tensor downstream has a row and the forward completes. The
        geometry is already diverged; GOLF's own divergence handling should be
        what decides its fate, not a crash.
        """
        (
            edge_index,
            edge_distance,
            edge_distance_vec,
            cell_offsets,
            cell_offset_distances,
            neighbors,
        ) = super().generate_graph(*args, **kwargs)

        if edge_index.shape[1] == 0:
            device = edge_index.device
            edge_index = torch.zeros((2, 1), dtype=torch.long, device=device)
            edge_distance = torch.full(
                (1,), self.max_radius, dtype=edge_distance.dtype, device=device
            )
            edge_distance_vec = torch.tensor(
                [[self.max_radius, 0.0, 0.0]],
                dtype=edge_distance_vec.dtype,
                device=device,
            )
            cell_offsets = torch.zeros(
                (1, 3), dtype=cell_offsets.dtype, device=device
            )
            cell_offset_distances = torch.zeros(
                (1, 3), dtype=cell_offset_distances.dtype, device=device
            )
            neighbors = torch.zeros_like(neighbors)
            neighbors[0] = 1

        return (
            edge_index,
            edge_distance,
            edge_distance_vec,
            cell_offsets,
            cell_offset_distances,
            neighbors,
        )

    def _predict(self, data) -> dict:
        data = self._prepare_inputs(data)
        outputs = dict(super().forward(data))

        energy_variance, force_variance = self._predict_variances(
            data.pos.shape[0], data.pos.device
        )
        outputs["energy_variance"] = energy_variance
        outputs["forces_variance"] = force_variance
        return outputs

    def forward(self, data):
        outputs = self.predict(data)
        return (
            outputs["energy"],
            outputs.get("forces"),
            outputs["energy_variance"],
            outputs["forces_variance"],
        )
