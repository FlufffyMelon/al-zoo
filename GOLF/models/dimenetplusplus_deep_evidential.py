import torch
import torch.nn as nn
from torch_scatter import scatter

from .dimenetplusplus_oc import DimeNetPlusPlusWrap


class DimeNetPlusPlusDeepEvidential(DimeNetPlusPlusWrap):
    """
    DimeNet++ model with Deep Evidential Regression capabilities.

    This model predicts:
    1. Global energy γ_E (scalar per molecule)
    2. Forces γ_F via backpropagation (vectors per atom)
    3. Evidential parameters ν, α, β for uncertainty estimation

    ``evidential_target`` selects what those parameters describe:
    - "forces": one triple per ATOM, read off the atom embeddings, describing
      the 3D force residual. Shapes [num_atoms].
    - "energy": one triple per MOLECULE, read off the atom embeddings summed
      over each molecule, describing the scalar energy residual. Shapes
      [num_molecules]. The sum is the same pooling the backbone uses to form
      the energy itself (dimenetplusplus_oc.py:535), so the evidential head
      sees exactly the representation the energy is predicted from.

    The heads are identical in both modes -- only their input differs -- so the
    return signature is unchanged and ActorDeepEvidential works either way.

    Uncertainty estimates are computed as:
    - Aleatoric uncertainty: E[σ²] = β / (α - 1)
    - Epistemic uncertainty: Var[μ] = β / (ν * (α - 1))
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
        evidential_target: str = "forces",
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

        assert evidential_target in ("forces", "energy"), (
            f"evidential_target must be 'forces' or 'energy', got {evidential_target!r}"
        )
        self.evidential_target = evidential_target

        # Network for predicting ν (nu) - positive parameter
        self.nu_nn = nn.Sequential(
            nn.Linear(node_latent_dim, node_latent_dim),
            nn.SiLU(),
            nn.Linear(node_latent_dim, node_latent_dim // 2),
            nn.SiLU(),
            nn.Linear(node_latent_dim // 2, node_latent_dim // 2),
            nn.SiLU(),
            nn.Linear(node_latent_dim // 2, 1),
            nn.Softplus(),  # Ensure ν > 0
        )

        # Network for predicting α (alpha) - must be > 1
        self.alpha_nn = nn.Sequential(
            nn.Linear(node_latent_dim, node_latent_dim),
            nn.SiLU(),
            nn.Linear(node_latent_dim, node_latent_dim // 2),
            nn.SiLU(),
            nn.Linear(node_latent_dim // 2, node_latent_dim // 2),
            nn.SiLU(),
            nn.Linear(node_latent_dim // 2, 1),
            nn.Softplus(),  # Will add 1 after to ensure α > 1
        )

        # Network for predicting β (beta) - positive parameter
        self.beta_nn = nn.Sequential(
            nn.Linear(node_latent_dim, node_latent_dim),
            nn.SiLU(),
            nn.Linear(node_latent_dim, node_latent_dim // 2),
            nn.SiLU(),
            nn.Linear(node_latent_dim // 2, node_latent_dim // 2),
            nn.SiLU(),
            nn.Linear(node_latent_dim // 2, 1),
            nn.Softplus(),  # Ensure β > 0
        )

    def forward(self, data):
        if self.regress_forces:
            data.pos.requires_grad_(True)

        # Get energy prediction (γ_E)
        energy = self._forward(data)

        if self.evidential_target == "energy":
            embeddings = scatter(
                self.atom_embeddings, data.batch, dim=0, dim_size=energy.size(0)
            )
        else:
            embeddings = self.atom_embeddings

        # ν (nu)
        nu = self.nu_nn(embeddings).squeeze(-1)

        # α (alpha), must be > 1
        alpha = self.alpha_nn(embeddings).squeeze(-1) + 1.0

        # β (beta)
        beta = self.beta_nn(embeddings).squeeze(-1)

        # Calculate forces by gradient if needed (γ_F)
        if self.regress_forces:
            forces = -1 * (
                torch.autograd.grad(
                    energy,
                    data.pos,
                    grad_outputs=torch.ones_like(energy),
                    create_graph=True,
                )[0]
            )
            return energy, forces, nu, alpha, beta

        return energy, None, nu, alpha, beta

    def compute_aleatoric_uncertainty(self, alpha, beta):
        """
        Compute aleatoric uncertainty: E[σ²_F_i] = β_i / (α_i - 1)

        Args:
            alpha: Per-atom alpha parameter [num_atoms]
            beta: Per-atom beta parameter [num_atoms]

        Returns:
            Aleatoric uncertainty per atom [num_atoms]
        """
        return beta / (alpha - 1 + 1e-8)

    def compute_epistemic_uncertainty(self, nu, alpha, beta):
        """
        Compute epistemic uncertainty: Var[μ_F_i] = β_i / (ν_i * (α_i - 1))

        Args:
            nu: Per-atom nu parameter [num_atoms]
            alpha: Per-atom alpha parameter [num_atoms]
            beta: Per-atom beta parameter [num_atoms]

        Returns:
            Epistemic uncertainty per atom [num_atoms]
        """
        return beta / (nu * (alpha - 1) + 1e-8)


