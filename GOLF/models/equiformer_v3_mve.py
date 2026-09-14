import math
from collections.abc import Sequence
from contextlib import nullcontext

import torch
import torch.nn as nn
from e3nn import o3
from torch_scatter import scatter

from .equiformer_v3 import EquiformerV3_OC
from .equiformer_v3.layer_norm import RMSNorm
from .equiformer_v3.so3 import SO3Linear
from .equiformer_v3.transformer_block import EquivariantGraphAttention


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
        use_dens: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**_to_plain_lists(kwargs))

        self.return_energy_variance = return_energy_variance
        self.return_force_variance = return_force_variance

        if self.return_force_variance:
            self.force_variance_nn = _variance_head(self.num_channels)
        if self.return_energy_variance:
            self.energy_variance_nn = _variance_head(self.num_channels)

        self.use_dens = use_dens
        if self.use_dens:
            self._build_dens()

    def _build_dens(self) -> None:
        """DeNS modules, as upstream's ``EquiformerV3DeNS_OC`` builds them.

        Denoising Non-Equilibrium Structures (Liao et al. 2024). Training
        corrupts some atoms' positions with Gaussian noise and asks the model to
        recover the noise. Plain denoising is only well posed at a minimum; off
        equilibrium the displacement that returns a structure to "its" geometry
        is ambiguous, so DeNS conditions on that geometry's forces: the label
        forces of each corrupted atom are encoded and added to its input
        features, and a second vector head predicts the noise. That supervises
        the model in exactly the off-equilibrium neighbourhood a relaxation
        traverses, which MPTrj frames alone do not.

        Two modules, both mirroring upstream:

        * ``force_embedding`` lifts a force into node-feature space: its
          spherical harmonics, scaled by |F|/sqrt(3), through an SO3Linear.
        * ``dens_block`` is a second force head, same construction as
          ``force_block``, reading the same trunk features.

        Direct mode only. Upstream also has a gradient-mode variant, but the
        configs here (and the upstream recipe this ports) are direct; refusing
        the combination is better than a half-supported path.
        """
        if not self.direct_prediction:
            raise ValueError(
                "use_dens=True needs direct_prediction=True: the denoising "
                "prediction comes from a direct vector head, and the gradient-"
                "mode forward has no DeNS path."
            )
        if not self.regress_forces:
            raise ValueError("use_dens=True needs regress_forces=True.")

        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax=self.lmax, p=1)
        self.force_embedding = SO3Linear(
            in_features=1,
            out_features=self.num_channels,
            lmax=self.lmax,
            bias=True,
        )
        # Constructed rather than deep-copied from force_block: the attention
        # holds a reference to the model's shared SO3Rotation, whose Wigner
        # matrices are set once per forward. A deepcopy would give dens_block a
        # private rotation that is never set.
        self.dens_block = EquivariantGraphAttention(
            num_in_channels=self.num_channels,
            num_hidden_channels=self.attn_hidden_channels,
            num_heads=self.num_heads,
            attn_alpha_channels=self.attn_alpha_channels,
            attn_value_channels=self.attn_value_channels,
            num_out_channels=1,
            lmax=self.lmax,
            mmax=self.mmax,
            so3_rotation=self.so3_rotation,
            grid_resolution_list=self.attn_grid_resolution_list,
            max_num_elements=self.max_num_elements,
            edge_channels_list=self.edge_channels_list,
            use_atom_edge_embedding=self.use_atom_edge_embedding,
            activation=("sep_s2" if not self.use_gate_force_head else "gate"),
            use_attn_renorm=self.use_attn_renorm,
            use_add_merge=self.use_add_merge,
            use_rad_l_parametrization=self.use_rad_l_parametrization,
            softcap=self.softcap,
            eps=self.attn_eps,
            alpha_drop=0.0,
            attn_mask_rate=0.0,
            attn_weights_drop=0.0,
            value_drop=0.0,
        )
        if "rms_norm" in self.norm_type and self.dens_block.alpha_norm is not None:
            del self.dens_block.alpha_norm
            self.dens_block.alpha_norm = RMSNorm(self.attn_alpha_channels)

        # The backbone applies _init_weights at the end of its own __init__,
        # before these existed. Only the new modules: re-applying to the whole
        # model would also reset the variance heads' biases.
        self.force_embedding.apply(self._init_weights)
        self.dens_block.apply(self._init_weights)

    def _dens_noise_mask(self, data, num_atoms: int, device) -> torch.Tensor:
        """Per-atom bool: which atoms were corrupted. All False off a DeNS batch."""
        if bool(getattr(data, "denoising_pos_forward", False)):
            return data.noise_mask.view(-1).to(torch.bool)
        return torch.zeros(num_atoms, dtype=torch.bool, device=device)

    def _dens_skip(self) -> bool:
        """Whether the DeNS modules can be left out of this forward entirely.

        Outside training no batch is corrupted, so both masks are all False and
        the modules contribute exactly nothing -- running them would only cost
        an extra attention block per call, which in an ASE relaxation is every
        optimizer step of every structure.

        In training they must run even on clean batches. Whether a batch is
        corrupted is drawn per rank, and DDP requires every rank to produce a
        gradient for every parameter on every step; a skipped module on one
        rank hangs the all-reduce. So in train mode they always run, with their
        contribution multiplied by an all-zero mask.
        """
        return (not self.use_dens) or (not self.training)

    def _dens_encode_forces(self, x, data):
        if self._dens_skip():
            return x
        num_atoms = data.pos.shape[0]
        noise_mask = self._dens_noise_mask(data, num_atoms, x.device)
        if bool(getattr(data, "denoising_pos_forward", False)):
            force_data = data.forces
        else:
            force_data = torch.zeros((num_atoms, 3), dtype=data.pos.dtype, device=x.device)

        force_sh = o3.spherical_harmonics(
            l=self.irreps_sh, x=force_data, normalize=True, normalization="component"
        )
        force_norm = force_data.norm(dim=-1, keepdim=True) / math.sqrt(3.0)
        embedding = (force_sh * force_norm).view(num_atoms, -1, 1)
        embedding = self.force_embedding(embedding)
        return x + embedding * noise_mask.view(-1, 1, 1)

    def _dens_mix_forces(
        self,
        forces,
        x,
        source_atomic_numbers,
        target_atomic_numbers,
        edge_distance,
        edge_index,
        edge_envelope_weight,
        data,
    ):
        if self._dens_skip():
            return forces
        denoising = self.dens_block(
            x,
            source_atomic_numbers,
            target_atomic_numbers,
            edge_distance,
            edge_index,
            edge_envelope_weight,
        )
        denoising = denoising.narrow(1, 1, 3).view(-1, 3)
        mask = self._dens_noise_mask(data, forces.shape[0], forces.device).view(-1, 1)
        # On corrupted atoms the "forces" slot carries the predicted noise, in
        # units of the noise std. The trainer knows which atoms those are and
        # scores each against the right target.
        return forces * (~mask) + denoising * mask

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
