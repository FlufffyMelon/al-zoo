import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter
from .dimenetplusplus_oc import DimeNetPlusPlusWrap


class DimeNetPlusPlusMVE(DimeNetPlusPlusWrap):
    """
    DimeNet++ model with Mean Variance Estimation (MVE) capabilities.

    This model predicts:
    1. Global energy (scalar per molecule)
    2. Forces via backpropagation (vectors per atom)
    3. Per-atom force variance (uncertainty estimates as a single scalar per atom)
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
        return_energy_variance: bool = True,
        return_force_variance: bool = True,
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

        self.return_energy_variance = return_energy_variance
        self.return_force_variance = return_force_variance

        # Add a separate network for predicting per-atom force variance
        if self.return_force_variance:
            self.force_variance_nn = nn.Sequential(
                nn.Linear(node_latent_dim, node_latent_dim),
                nn.SiLU(),
                nn.Linear(node_latent_dim, node_latent_dim // 2),
                nn.SiLU(),
                nn.Linear(node_latent_dim // 2, node_latent_dim // 2),
                nn.SiLU(),
                nn.Linear(node_latent_dim // 2, 1),  # Predict single scalar variance per atom
                nn.Softplus()  # Ensure positive variances
            )

        # Add a separate network for predicting per-atom energy variance
        if self.return_energy_variance:
            self.energy_variance_nn = nn.Sequential(
                nn.Linear(node_latent_dim, node_latent_dim),
                nn.SiLU(),
                nn.Linear(node_latent_dim, node_latent_dim // 2),
                nn.SiLU(),
                nn.Linear(node_latent_dim // 2, node_latent_dim // 2),
                nn.SiLU(),
                nn.Linear(node_latent_dim // 2, 1),  # Predict single scalar variance per atom
                nn.Softplus()  # Ensure positive variances
            )

    @torch.enable_grad()
    def forward(self, data):
        # @torch.enable_grad() ensures force computation via autograd.grad works
        # correctly even when the caller is inside torch.no_grad() context.
        if self.regress_forces:
            data.pos.requires_grad_(True)

        # Get energy prediction
        energy = self._forward(data)

        # Compute per-atom variance prediction from atom embeddings
        # Shape: [num_atoms, 1]
        if self.return_force_variance:
            force_variance = self.force_variance_nn(self.atom_embeddings).squeeze(-1)  # Squeeze to get [num_atoms]
        else:
            force_variance = torch.zeros(data.num_nodes).to(data.pos.device)

        if self.return_energy_variance:
            energy_variance = self.energy_variance_nn(self.atom_embeddings).squeeze(-1)  # Squeeze to get [num_atoms]
        else:
            energy_variance = torch.zeros(data.num_nodes).to(data.pos.device)

        # Calculate forces by gradient if needed
        if self.regress_forces:
            forces = -1 * (
                torch.autograd.grad(
                    energy,
                    data.pos,
                    grad_outputs=torch.ones_like(energy),
                    create_graph=self.training,
                )[0]
            )
            return energy, forces, energy_variance, force_variance

        return energy, None, energy_variance, force_variance
