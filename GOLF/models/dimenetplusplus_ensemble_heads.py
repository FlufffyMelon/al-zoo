# Ported / adapted from the metatrain repository:
# https://github.com/metatensor/metatrain
# Original concept: src/metatrain/uncertainty/ensemble/model.py
# License: BSD 3-Clause (metatrain)
#
# Algorithm: Ensemble of Readout Heads uncertainty estimation.
# A single shared DimeNet++ backbone with N independently-initialised
# readout heads.  Uncertainty = variance across head predictions.
#
# This module provides DimeNetPlusPlusEnsembleHeads, a subclass of
# DimeNetPlusPlusWrap that builds N heads and computes per-atom isotropic
# force variance as the AL acquisition signal.

import torch
import torch.nn as nn
from torch_scatter import scatter

from .dimenetplusplus_oc import DimeNetPlusPlusWrap


def _make_head(node_latent_dim: int) -> nn.Sequential:
    """Build one readout head with the same architecture as the parent's
    regr_or_cls_nn (Linear(D,D), SiLU, Linear(D,D//2), SiLU,
    Linear(D//2,D//2), SiLU, Linear(D//2,1)) where D=node_latent_dim.
    Each call produces a fresh, independently-initialised instance.
    """
    D = node_latent_dim
    return nn.Sequential(
        nn.Linear(D, D),
        nn.SiLU(),
        nn.Linear(D, D // 2),
        nn.SiLU(),
        nn.Linear(D // 2, D // 2),
        nn.SiLU(),
        nn.Linear(D // 2, 1),
    )


class DimeNetPlusPlusEnsembleHeads(DimeNetPlusPlusWrap):
    """DimeNet++ with an ensemble of readout heads for uncertainty estimation.

    A single shared backbone produces per-atom embeddings P; N independent
    heads each predict a per-molecule energy.  Forces per head come from
    separate autograd passes.

    Return tuple (energy, forces, energy_variance, force_variance) matches
    the DimeNetPlusPlusMVE signature so the existing MVE trainer path (MSE
    energy loss + NLLLossMVE force loss) works unchanged.

    Uncertainty signals
    -------------------
    force_variance : shape [num_atoms]
        Per-atom isotropic variance: (1/3) * sum_c Var_h(F_h[i, c]).
        This is the primary AL acquisition signal.
    energy_variance : shape [num_mols]
        Population variance of per-molecule energies across heads.
    """

    def __init__(
        self,
        node_latent_dim: int,
        use_pbc: bool = True,
        regress_forces: bool = True,
        hidden_channels: int = 128,
        num_blocks: int = 4,
        int_emb_size: int = 64,
        basis_emb_size: int = 8,
        out_emb_channels: int = 256,
        num_spherical: int = 7,
        num_radial: int = 6,
        otf_graph: bool = False,
        cutoff: float = 10.0,
        envelope_exponent: int = 5,
        num_before_skip: int = 1,
        num_after_skip: int = 2,
        num_output_layers: int = 3,
        num_heads: int = 5,
    ) -> None:
        super().__init__(
            node_latent_dim=node_latent_dim,
            use_pbc=use_pbc,
            regress_forces=regress_forces,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            int_emb_size=int_emb_size,
            basis_emb_size=basis_emb_size,
            out_emb_channels=out_emb_channels,
            num_spherical=num_spherical,
            num_radial=num_radial,
            otf_graph=otf_graph,
            cutoff=cutoff,
            envelope_exponent=envelope_exponent,
            num_before_skip=num_before_skip,
            num_after_skip=num_after_skip,
            num_output_layers=num_output_layers,
        )

        self.num_heads = num_heads

        # N independently-initialised readout heads. The parent already built
        # self.regr_or_cls_nn with exactly this architecture, so it becomes
        # head 0 instead of sitting unused: DDP is constructed with
        # find_unused_parameters=False, and a parameter that never reaches the
        # loss aborts the backward pass.
        self.heads = nn.ModuleList(
            [self.regr_or_cls_nn]
            + [_make_head(node_latent_dim) for _ in range(num_heads - 1)]
        )

    @torch.enable_grad()
    def forward(self, data):
        """Ensemble-of-heads forward pass.

        Returns
        -------
        tuple
            (mean_energy, mean_forces, energy_variance, force_variance)
            when regress_forces=True, otherwise
            (mean_energy, None, energy_variance, None).

            mean_energy      : [num_mols]
            mean_forces      : [num_atoms, 3]
            energy_variance  : [num_mols]   (population variance across heads)
            force_variance   : [num_atoms]  (isotropic per-atom pop. variance)
        """
        if self.regress_forces:
            data.pos.requires_grad_(True)

        # ------------------------------------------------------------------
        # Backbone: duplicate of DimeNetPlusPlusWrap._forward up to P_dense.
        # Kept in-line (as in dimenetplusplus_llpr.py) so we have access to
        # pos/data mid-computation without a second method call.
        # ------------------------------------------------------------------
        pos = data.pos
        batch = data.batch
        (
            edge_index,
            dist,
            _,
            cell_offsets,
            offsets,
            neighbors,
        ) = self._generate_graph(data)

        data.edge_index = edge_index
        data.cell_offsets = cell_offsets
        data.neighbors = neighbors
        j, i = edge_index

        _, _, idx_i, idx_j, idx_k, idx_kj, idx_ji = self.triplets(
            edge_index,
            data.cell_offsets,
            num_nodes=data.z.size(0),
        )

        # Angles
        pos_i = pos[idx_i].detach()
        pos_j = pos[idx_j].detach()
        if self.use_pbc:
            pos_ji = pos[idx_j].detach() - pos_i + offsets[idx_ji]
            pos_kj = pos[idx_k].detach() - pos_j + offsets[idx_kj]
        else:
            pos_ji = pos[idx_j].detach() - pos_i
            pos_kj = pos[idx_k].detach() - pos_j

        a = (pos_ji * pos_kj).sum(dim=-1)
        b = torch.linalg.cross(pos_ji, pos_kj).norm(dim=-1)
        angle = torch.atan2(b, a)

        rbf = self.rbf(dist)
        sbf = self.sbf(dist, angle, idx_kj)

        # Embedding block
        x = self.emb(data.z.long(), rbf, i, j)
        P = self.output_blocks[0](x, rbf, i, num_nodes=pos.size(0))

        # Interaction blocks
        for interaction_block, output_block in zip(
            self.interaction_blocks, self.output_blocks[1:]
        ):
            x = interaction_block(x, rbf, sbf, idx_kj, idx_ji)
            P += output_block(x, rbf, i, num_nodes=pos.size(0))

        # Detached because no consumer reads these through autograd, unlike
        # MVE/DeepEvidential whose variance heads do; storing them with a graph
        # attached would pin the previous step's graph to a module attribute.
        self.atom_embeddings = P.detach()

        # Pool atoms → per-molecule embeddings
        if batch is None:
            P_dense = P.sum(dim=0)
        else:
            P_dense = scatter(P, batch, dim=0)

        # ------------------------------------------------------------------
        # Per-head energy and forces
        # ------------------------------------------------------------------
        E_list = []
        F_list = []

        for h, head in enumerate(self.heads):
            E_h = torch.flatten(head(P_dense))  # [num_mols]
            E_list.append(E_h)

            if self.regress_forces:
                F_h = -torch.autograd.grad(
                    E_h,
                    data.pos,
                    grad_outputs=torch.ones_like(E_h),
                    create_graph=self.training,
                    retain_graph=True,
                )[0]  # [num_atoms, 3]
                F_list.append(F_h)

        # ------------------------------------------------------------------
        # Aggregate
        # ------------------------------------------------------------------
        energies = torch.stack(E_list, dim=0)          # [N, num_mols]
        mean_energy = energies.mean(0)                  # [num_mols]
        energy_variance = energies.var(0, unbiased=False)  # [num_mols]

        if self.regress_forces:
            forces_stack = torch.stack(F_list, dim=0)      # [N, num_atoms, 3]
            mean_forces = forces_stack.mean(0)              # [num_atoms, 3]
            # Per-atom isotropic variance: (1/3) * sum_c Var_h(F_h[i,c])
            # forces_stack.var(0) -> [num_atoms, 3]; .mean(-1) -> [num_atoms]
            force_variance = forces_stack.var(0, unbiased=False).mean(dim=-1)
            return mean_energy, mean_forces, energy_variance, force_variance

        return mean_energy, None, energy_variance, None
