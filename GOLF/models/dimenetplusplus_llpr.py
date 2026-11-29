# Ported / adapted from the metatrain repository:
# https://github.com/metatensor/metatrain
# Original: src/metatrain/uncertainty/llpr/model.py
# License: BSD 3-Clause (metatrain)
#
# Algorithm: Last Layer Prediction Rigidity (LLPR).
# Reference: https://iopscience.iop.org/article/10.1088/2632-2153/ad805f
#
# This module provides DimeNetPlusPlusLLPR, a subclass of DimeNetPlusPlusWrap
# that registers covariance / Cholesky / multiplier buffers and computes
# per-molecule energy uncertainty via the LLPR method.

import logging
from typing import Literal

import torch
import torch.nn as nn
from torch_scatter import scatter

from .dimenetplusplus_oc import DimeNetPlusPlusWrap
from GOLF.uncertainty.llpr_calibration import RatioCalibrator

logger = logging.getLogger(__name__)


class DimeNetPlusPlusLLPR(DimeNetPlusPlusWrap):
    """DimeNet++ with LLPR (Last Layer Prediction Rigidity) uncertainty.

    The per-molecule energy uncertainty is:

        σ_E = α · ‖ L⁻¹ f ‖₂

    where
      * ``f``        — the pooled per-atom embedding ``P_dense`` (dimension
                       ``node_latent_dim``), i.e. the input to the readout MLP
      * ``C``        — covariance matrix  C = Σ (f/n)ᵀ (f/n)  [K×K]
      * ``L``        — lower Cholesky factor of  ½(C+Cᵀ) + rI  [K×K, float64]
      * ``α``        — scalar calibration multiplier

    The asymmetric normalisation (covariance over ``f/n_atoms``, σ_E over raw
    ``f``) is metatrain's: it keeps σ_E extensive, matching the total energy.

    ``f`` is the *pooled* embedding rather than the activation feeding the final
    Linear. The latter is only ``node_latent_dim // 2`` wide, and on the GOLF
    baseline about half its units are dead — the covariance comes out rank 22/25
    with eigenvalues spanning 27 orders of magnitude, so σ_E is dominated by
    null-space noise. ``P_dense`` is full rank and is also the direct analogue of
    metatrain's feature (a sum of per-atom features). Note this makes the readout
    nonlinear in ``f``, so the linear-head assumption behind LLPR holds only
    approximately.

    A second, independent branch does the same for forces. A force component is
    also a linear functional of the last-layer weights,

        F_ia = -∂E/∂r_ia = w_Lᵀ g_ia,   g_ia = -∂f/∂r_ia,

    so the prediction-rigidity formula applies verbatim with the feature vector
    replaced by a column of the feature Jacobian:

        σ_F,ia = α_F · ‖ L_F⁻¹ g_ia ‖₂

    and the covariance built from the same Jacobian, C_F = Σ_s J_s J_sᵀ, which
    is the force block of the GGN Hessian. See docs/llpr_forces.md.

    Buffer names (all stored in the model state_dict and saved by light_save):
      * ``ll_covariance``   [K×K, float64]
      * ``ll_cholesky``     [K×K, float64]  — float64 for numerical stability
      * ``ll_multiplier``   []  (scalar)
      * ``ll_regularizer``  []  (scalar, the r used during last Cholesky call)
      * ``ll_force_covariance`` / ``ll_force_cholesky`` /
        ``ll_force_multiplier`` / ``ll_force_regularizer`` — force branch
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

        # K = dimension of the pooled per-atom embedding P_dense
        K = node_latent_dim

        # float64: entries reach ~1e4 while the informative eigenvalues are
        # <=1e-3, so float32 roundoff (~1e-3 absolute here) erases the small
        # eigendirections that sigma_E is most sensitive to.
        self.register_buffer(
            "ll_covariance",
            torch.zeros(K, K, dtype=torch.float64),
        )
        # Cholesky factor kept in float64 for numerical stability.
        self.register_buffer(
            "ll_cholesky",
            torch.zeros(K, K, dtype=torch.float64),
        )
        # Scalar calibration multiplier (α), initialised to 1.
        self.register_buffer(
            "ll_multiplier",
            torch.tensor(1.0, dtype=torch.float32),
        )
        # The regulariser r used in the last compute_cholesky() call.
        self.register_buffer(
            "ll_regularizer",
            torch.tensor(0.0, dtype=torch.float64),
        )

        # --- Force branch (see docs/llpr_forces.md) ------------------------
        # C_F = Σ_s J_s J_sᵀ with J_s = ∂f_s/∂r_s. Unlike f, the Jacobian
        # columns are intensive (a feature only responds to atoms inside the
        # cutoff), so there is no n_atoms normalisation on this branch.
        self.register_buffer(
            "ll_force_covariance",
            torch.zeros(K, K, dtype=torch.float64),
        )
        self.register_buffer(
            "ll_force_cholesky",
            torch.zeros(K, K, dtype=torch.float64),
        )
        self.register_buffer(
            "ll_force_multiplier",
            torch.tensor(1.0, dtype=torch.float32),
        )
        self.register_buffer(
            "ll_force_regularizer",
            torch.tensor(0.0, dtype=torch.float64),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _pool_atoms(self, P: torch.Tensor, batch) -> torch.Tensor:
        """Sum per-atom embeddings P into per-molecule embeddings P_dense."""
        if batch is None:
            return P.sum(dim=0, keepdim=True)
        return scatter(P, batch, dim=0)

    # ------------------------------------------------------------------
    # Override _forward so we can split regr_or_cls_nn into f and head
    # ------------------------------------------------------------------

    @torch.enable_grad()
    def _forward(self, data):
        """Run the DimeNet++ backbone and return (energy, P_dense).

        We duplicate the last few lines of the parent _forward to intercept
        P_dense so we can expose the last-layer feature.  Everything up to
        the atom pooling is identical; we call the parent's private blocks
        directly rather than calling super()._forward() to avoid running
        the final Linear twice.
        """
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

        # Store per-atom embeddings (kept for compatibility)
        self.atom_embeddings = P

        # Pool atoms to molecules
        P_dense = self._pool_atoms(P, batch)

        energy = torch.flatten(self.regr_or_cls_nn(P_dense))

        # Cache the LLPR feature for uncertainty computation
        self._last_f = P_dense
        self._last_batch = batch

        return energy

    @torch.enable_grad()
    def forward(self, data):
        """Forward pass returning (energy, forces[, energy_uncertainty]).

        During training (self.training=True) or when the Cholesky is all-zero
        (covariance not yet computed), only (energy, forces) are returned.
        When the Cholesky has been set (via compute_cholesky()), the return is
        (energy, forces, energy_uncertainty) where energy_uncertainty has shape
        (n_molecules,).

        The actor reads all return values, so ActorLLPR unpacks accordingly.
        """
        if self.regress_forces:
            data.pos.requires_grad_(True)

        energy = self._forward(data)

        if self.regress_forces:
            forces = -1 * (
                torch.autograd.grad(
                    energy,
                    data.pos,
                    grad_outputs=torch.ones_like(energy),
                    create_graph=self.training,
                )[0]
            )
        else:
            forces = None

        # Compute energy uncertainty if Cholesky is ready
        chol = self.ll_cholesky
        if chol.abs().sum() > 0:
            uncertainty = self._compute_uncertainty(self._last_f, self._last_batch)
            return energy, forces, uncertainty

        return energy, forces, None

    # ------------------------------------------------------------------
    # LLPR covariance / calibration methods
    # ------------------------------------------------------------------

    def reset_covariance(self) -> None:
        """Zero the covariance accumulator."""
        self.ll_covariance.zero_()

    @torch.no_grad()
    def accumulate_covariance(self, batch) -> None:
        """Accumulate C += (f/n)ᵀ (f/n) for one mini-batch of molecules.

        Parameters
        ----------
        batch:
            A ``torch_geometric.data.Batch`` with fields ``z``, ``pos``,
            ``batch``, etc. — as yielded by the training dataloader.
        """
        # Run backbone (no grad needed)
        _ = self._forward(batch)

        f = self._last_f  # (n_mols, K)
        b = self._last_batch  # (n_atoms,)

        # n_atoms per molecule
        if b is None:
            n_atoms = torch.tensor(
                [batch.num_nodes], dtype=f.dtype, device=f.device
            )
        else:
            n_atoms = scatter(
                torch.ones(b.shape[0], dtype=f.dtype, device=f.device),
                b,
                dim=0,
            )  # (n_mols,)

        # Normalise: f_norm shape (n_mols, K)
        f_norm = f / n_atoms.unsqueeze(1)

        # Accumulate outer products: C += f_normᵀ f_norm
        f_norm = f_norm.to(torch.float64)
        self.ll_covariance += f_norm.T @ f_norm

    def finalize_covariance(self, distributed: bool = False) -> None:
        """All-reduce covariance across DDP ranks if ``distributed=True``."""
        if distributed and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
            torch.distributed.all_reduce(
                self.ll_covariance, op=torch.distributed.ReduceOp.SUM
            )

    @staticmethod
    def _cholesky_auto(C: torch.Tensor, tag: str):
        """Lower Cholesky of ½(C+Cᵀ)+rI, with r raised until it succeeds.

        Returns ``(L, r)``. Follows metatrain: start at r=1e-20 and multiply by
        10 until the matrix is positive-definite.
        """
        C_sym = 0.5 * (C + C.T)
        K = C.shape[0]
        eye = torch.eye(K, dtype=torch.float64, device=C.device)

        r = 1e-20
        while r < 1e16:
            try:
                L = torch.linalg.cholesky(C_sym + r * eye)
                logger.info(f"[LLPR] {tag} Cholesky computed with regularizer r={r:.1e}")
                return L, r
            except RuntimeError:
                r *= 10.0

        raise RuntimeError(
            f"[LLPR] {tag}: could not find a regulariser r < 1e16 that makes the "
            "covariance matrix positive-definite. Check that the covariance was "
            "accumulated over sufficient data."
        )

    def compute_cholesky(self, force_weight: float = 0.0) -> None:
        """Compute the lower Cholesky factor of ½(C+Cᵀ)+rI in float64.

        Uses the metatrain auto-search strategy: start with r=1e-20 and
        multiply by 10 until the matrix is positive-definite.  The used
        regulariser is stored in ``ll_regularizer``.

        ``force_weight`` mixes the force covariance into the energy Hessian
        (w_F/w_E of the training loss). The metatrain default 0 assumes the last
        layer was fit on energies alone; GOLF trains almost entirely on forces,
        so a non-zero weight is the theoretically consistent choice here.
        """
        C = self.ll_covariance.to(torch.float64)
        if force_weight != 0.0:
            C = C + force_weight * self.ll_force_covariance.to(torch.float64)
        L, r = self._cholesky_auto(C, "energy")
        self.ll_cholesky.copy_(L)
        self.ll_regularizer.fill_(r)

    def reset_multiplier(self) -> None:
        """Reset calibration multiplier to 1.0 (before re-calibration)."""
        self.ll_multiplier.fill_(1.0)

    def calibrate_multiplier(
        self,
        residuals: torch.Tensor,
        uncertainties: torch.Tensor,
        method: Literal["squared_residuals", "absolute_residuals"] = "squared_residuals",
        distributed: bool = True,
    ) -> None:
        """Update ``ll_multiplier`` from pre-computed residuals and uncertainties.

        Typically called after iterating over the eval dataset and collecting
        all (residual, raw_sigma) pairs; the pipeline hook does this
        accumulation externally and passes the concatenated tensors here.

        Parameters
        ----------
        residuals:
            Predicted energy − true energy; shape ``(N,)``.
        uncertainties:
            Raw per-molecule σ_E (without multiplier); shape ``(N,)``.
        method:
            ``"squared_residuals"`` (NLL-optimal) or ``"absolute_residuals"``.
        """
        cal = RatioCalibrator(method=method)
        cal.update(
            uncertainty_name="energy_uncertainty",
            residuals=residuals,
            uncertainties=uncertainties,
        )
        multipliers = cal.finalize(distributed=distributed)
        alpha = multipliers["energy_uncertainty"].to(
            dtype=self.ll_multiplier.dtype,
            device=self.ll_multiplier.device,
        )
        self.ll_multiplier.copy_(alpha)

    # ------------------------------------------------------------------
    # Uncertainty computation (used in forward and by external callers)
    # ------------------------------------------------------------------

    def _compute_uncertainty(
        self,
        f: torch.Tensor,
        batch,
    ) -> torch.Tensor:
        """Compute per-molecule σ_E = α · ‖ L⁻¹ f ‖₂.

        ``f`` is used unnormalised here even though the covariance was built from
        ``f / n_atoms`` — see the class docstring.

        Parameters
        ----------
        f:
            LLPR features (pooled embeddings), shape ``(n_mols, K)``.
        batch:
            Unused; kept so callers can pass the batch index tensor.

        Returns
        -------
        torch.Tensor
            Shape ``(n_mols,)``, dtype float32.
        """
        L = self.ll_cholesky  # (K, K) lower triangular, float64

        # v = L⁻¹ fᵀ  →  v shape (K, n_mols)
        v = torch.linalg.solve_triangular(
            L,
            f.to(torch.float64).T,
            upper=False,
        )

        # σ_E per molecule = sqrt(Σ_k v_k²)
        sigma = torch.sqrt((v ** 2).sum(dim=0))  # (n_mols,)

        # Apply calibration multiplier
        sigma = sigma * self.ll_multiplier.to(torch.float64)

        return sigma.to(torch.float32)

    def compute_uncertainty_for_batch(self, data) -> torch.Tensor:
        """Run the model and return per-molecule energy uncertainty.

        Convenience method used by the oracle (no-grad context expected from
        the caller).

        Returns
        -------
        torch.Tensor
            Shape ``(n_mols,)``.
        """
        _ = self._forward(data)
        return self._compute_uncertainty(self._last_f, self._last_batch)

    # ------------------------------------------------------------------
    # Force branch: LLPR applied to the position-derivatives of the energy
    # ------------------------------------------------------------------

    def _feature_jacobian(self, f, pos, chunk_size: int = 0) -> torch.Tensor:
        """J[k, i, a] = ∂f_k/∂r_{ia} for the cached feature ``f``.

        ``f`` is the per-molecule feature of shape (n_mols, K); the Jacobian is
        block-diagonal over molecules (a molecule's feature does not depend on
        another molecule's atoms), so one backward per feature component covers
        the whole batch at once.

        Parameters
        ----------
        chunk_size:
            Feature components differentiated per backward call. 0 means all K
            at once via ``is_grads_batched`` (fastest, K× the activation memory
            of one backward); 1 falls back to a plain loop with no vmap.

        Returns
        -------
        torch.Tensor
            Shape (K, n_atoms, 3).
        """
        n_mols, K = f.shape
        eye = torch.eye(K, dtype=f.dtype, device=f.device)

        if chunk_size == 1:
            rows = []
            for k in range(K):
                (g,) = torch.autograd.grad(
                    f, pos, grad_outputs=eye[k].expand(n_mols, K),
                    retain_graph=True,
                )
                rows.append(g)
            return torch.stack(rows, dim=0)

        step = chunk_size if chunk_size > 0 else K
        rows = []
        for start in range(0, K, step):
            basis = eye[start : start + step]  # (c, K)
            (g,) = torch.autograd.grad(
                f, pos,
                grad_outputs=basis.unsqueeze(1).expand(-1, n_mols, -1),
                retain_graph=True,
                is_grads_batched=True,
            )
            rows.append(g)
        return torch.cat(rows, dim=0)

    @torch.enable_grad()
    def compute_feature_jacobian(self, data, chunk_size: int = 0) -> torch.Tensor:
        """Run the backbone and return J = ∂f/∂r, shape (K, n_atoms, 3)."""
        data.pos.requires_grad_(True)
        _ = self._forward(data)
        return self._feature_jacobian(self._last_f, data.pos, chunk_size)

    def reset_force_covariance(self) -> None:
        """Zero the force covariance accumulator."""
        self.ll_force_covariance.zero_()

    def accumulate_force_covariance(self, batch, chunk_size: int = 0) -> None:
        """Accumulate C_F += J Jᵀ for one mini-batch of molecules.

        Summing J Jᵀ is exactly Σ_{i,a} g_{ia} g_{ia}ᵀ over every atom and
        Cartesian component, i.e. the force block of the GGN Hessian.
        """
        J = self.compute_feature_jacobian(batch, chunk_size)
        J_flat = J.reshape(J.shape[0], -1).to(torch.float64)
        with torch.no_grad():
            self.ll_force_covariance += J_flat @ J_flat.T

    def finalize_force_covariance(self, distributed: bool = False) -> None:
        """All-reduce the force covariance across DDP ranks."""
        if distributed and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
            torch.distributed.all_reduce(
                self.ll_force_covariance, op=torch.distributed.ReduceOp.SUM
            )

    def compute_force_cholesky(self, energy_weight: float = 0.0) -> None:
        """Factorise the force-branch Hessian into ``ll_force_cholesky``.

        ``energy_weight`` mixes in the energy covariance, reproducing the full
        GGN Hessian ``w_E·C_E + w_F·C_F`` of a loss trained on both targets
        (with the ratio expressed relative to w_F=1). The default 0 is the
        force-only Hessian, which matches GOLF's force-dominated training
        (energy_loss_coef 0.01 vs force_loss_coef 1.0).
        """
        C = self.ll_force_covariance.to(torch.float64)
        if energy_weight != 0.0:
            C = C + energy_weight * self.ll_covariance.to(torch.float64)
        L, r = self._cholesky_auto(C, "force")
        self.ll_force_cholesky.copy_(L)
        self.ll_force_regularizer.fill_(r)

    def reset_force_multiplier(self) -> None:
        """Reset the force calibration multiplier to 1.0."""
        self.ll_force_multiplier.fill_(1.0)

    def calibrate_force_multiplier(
        self,
        residuals: torch.Tensor,
        uncertainties: torch.Tensor,
        method: Literal["squared_residuals", "absolute_residuals"] = "squared_residuals",
        distributed: bool = True,
    ) -> None:
        """Update ``ll_force_multiplier`` from per-component force residuals.

        Both arguments are flat tensors over (atom, Cartesian component) pairs;
        calibrating on components rather than on per-atom aggregates keeps α_F
        tied to a single, unambiguous normalisation.
        """
        cal = RatioCalibrator(method=method)
        cal.update(
            uncertainty_name="force_uncertainty",
            residuals=residuals,
            uncertainties=uncertainties,
        )
        multipliers = cal.finalize(distributed=distributed)
        alpha = multipliers["force_uncertainty"].to(
            dtype=self.ll_force_multiplier.dtype,
            device=self.ll_force_multiplier.device,
        )
        self.ll_force_multiplier.copy_(alpha)

    def _compute_force_uncertainty(self, J: torch.Tensor) -> torch.Tensor:
        """Per-component σ_F = α_F · ‖L_F⁻¹ g_{ia}‖₂, shape (n_atoms, 3)."""
        L = self.ll_force_cholesky
        K = J.shape[0]
        v = torch.linalg.solve_triangular(
            L,
            J.reshape(K, -1).to(torch.float64),
            upper=False,
        )
        sigma = torch.sqrt((v ** 2).sum(dim=0)).reshape(J.shape[1], 3)
        sigma = sigma * self.ll_force_multiplier.to(torch.float64)
        return sigma.to(torch.float32)

    @torch.enable_grad()
    def predict_with_force_uncertainty(self, data, chunk_size: int = 0):
        """Return (energy, forces, σ_F) with σ_F per component, (n_atoms, 3).

        Shares one backbone pass between the force prediction and the Jacobian.
        """
        data.pos.requires_grad_(True)
        energy = self._forward(data)
        forces = -torch.autograd.grad(
            energy,
            data.pos,
            grad_outputs=torch.ones_like(energy),
            retain_graph=True,
        )[0]
        J = self._feature_jacobian(self._last_f, data.pos, chunk_size)
        sigma = self._compute_force_uncertainty(J)
        return energy.detach(), forces.detach(), sigma

    @staticmethod
    def per_atom_force_uncertainty(sigma_components: torch.Tensor) -> torch.Tensor:
        """Isotropic per-atom σ from per-component σ: sqrt(mean over x,y,z)."""
        return sigma_components.pow(2).mean(dim=-1).sqrt()
