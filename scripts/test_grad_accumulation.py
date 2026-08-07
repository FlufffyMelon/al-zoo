"""Verify GOLFTrainer gradient accumulation.

The property that matters: accumulating over N micro-batches must land in the
same place as one optimizer step on the concatenated batch. Also checks that
non-boundary batches do not move the weights, that total_it counts optimizer
steps, and that per-batch schedulers advance once per optimizer step.

Needs one GPU (GOLFTrainer wraps the model in DDP on a CUDA device):

    torchrun --nproc_per_node=1 scripts/test_grad_accumulation.py
"""

import copy
import math
import os
import sys

import torch
import torch.distributed as dist
from torch import nn
from torch_geometric.data import Batch, Data
from torch_scatter import scatter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GOLF.GOLF_actor import ActorMVE  # noqa: E402
from GOLF.models import EquiformerV3MVE  # noqa: E402
from GOLF.models.losses import DDPLoss, MSELoss, NLLLossMVE  # noqa: E402
from GOLF.train import GOLFTrainer  # noqa: E402

MODEL_KWARGS = dict(
    use_pbc=True,
    use_pbc_single=True,
    otf_graph=True,
    regress_forces=True,
    regress_stress=False,
    direct_prediction=False,
    max_neighbors=20,
    max_radius=5.0,
    num_radial_basis=8,
    num_layers=2,
    num_channels=32,
    attn_hidden_channels=16,
    num_heads=4,
    attn_alpha_channels=16,
    attn_value_channels=8,
    ffn_hidden_channels=32,
    lmax=2,
    mmax=2,
    attn_grid_resolution_list=[10, 6],
    ffn_grid_resolution_list=[10, 10],
    edge_channels=32,
    gradient_checkpointing_block_list=[0, 0],
    avg_num_nodes=1,
    return_energy_variance=False,
    return_force_variance=True,
)


def make_crystal(seed: int, n_cells: int = 2, lattice: float = 5.43) -> Data:
    g = torch.Generator().manual_seed(seed)
    basis = torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    positions = [
        (basis + torch.tensor([i, j, k], dtype=torch.float)) / n_cells
        for i in range(n_cells)
        for j in range(n_cells)
        for k in range(n_cells)
    ]
    frac = torch.cat(positions, dim=0)
    frac = frac + 0.01 * torch.randn(frac.shape, generator=g)
    cell_len = lattice * n_cells

    n = frac.shape[0]
    data = Data(z=torch.full((n,), 14, dtype=torch.long), pos=frac * cell_len)
    data.cell = (torch.eye(3) * cell_len).view(1, 3, 3)
    data.pbc = torch.tensor([True, True, True]).view(1, 3)
    data.natoms = torch.tensor([n], dtype=torch.long)
    # Targets
    data.energy = torch.randn(1, generator=g) * 0.1
    data.forces = torch.randn(n, 3, generator=g) * 0.01
    return data


class LinearMVEStub(nn.Module):
    """Minimal well-conditioned stand-in for an MVE actor.

    The equivalence between accumulation and a large batch is exact in real
    arithmetic, so proving it needs a model whose gradients are not
    ill-conditioned. EquiformerV3 at random init with avg_num_nodes=1 produces
    parameter gradients of order 1e2 built from large cancelling contributions;
    a 4e-7 float32 difference in the forward (which is all that different batch
    layouts produce) is amplified to percent-level differences in those
    gradients. That is a property of the architecture, not of accumulation, and
    it would mask the thing under test.

    Everything here is linear or quadratic in the parameters, so grouping the
    same samples differently changes the gradient only at float epsilon.
    """

    def __init__(self) -> None:
        super().__init__()
        self.energy_lin = nn.Linear(3, 1, bias=False)
        self.force_lin = nn.Linear(3, 3, bias=False)
        self.log_var = nn.Parameter(torch.zeros(1))

    def forward(self, batch, train: bool = False):
        node_energy = self.energy_lin(batch.pos).squeeze(-1)
        energy = scatter(node_energy, batch.batch, dim_size=batch.num_graphs)
        forces = self.force_lin(batch.pos)
        variance = torch.nn.functional.softplus(self.log_var).expand(
            batch.pos.shape[0]
        )
        return {"energy": energy, "forces": forces, "forces_variance": variance}


def build_trainer_amp(model, grad_accumulation_steps, steps_per_epoch, epochs, *, use_amp):
    return build_trainer(
        model, grad_accumulation_steps, steps_per_epoch, epochs, use_amp=use_amp
    )


def build_trainer(
    model, grad_accumulation_steps, steps_per_epoch, epochs, use_amp: bool = False
):
    """GOLFTrainer with a constant LR, so accumulation is the only variable.

    Plain SGD, not AdamW: Adam's first step is lr * g / (|g| + eps), i.e. roughly
    lr * sign(g), so a parameter whose gradient is numerically ~0 flips sign
    under float noise and moves by a full +-lr. That swamps the comparison. SGD
    moves proportionally to the gradient, so parameter equality is a faithful
    proxy for gradient equality.
    """
    actor = (
        model
        if isinstance(model, LinearMVEStub)
        else ActorMVE(nnp=model, forces_norm_limit=None, device=0)
    )
    return GOLFTrainer(
        nnp=actor,
        optimizer=lambda p: torch.optim.SGD(p, lr=1e-2),
        lr_scheduler=_ConstantPartial(),
        energy_loss=DDPLoss(loss=MSELoss(), reduction="mean"),
        force_loss=DDPLoss(loss=NLLLossMVE(), reduction="mean"),
        energy_loss_coef=1.0,
        force_loss_coef=0.01,
        batch_size=2,
        # High, so clipping never fires and cannot mask a scaling error.
        clip_value=1.0e9,
        onecycle_steps_per_epoch=steps_per_epoch,
        onecycle_epochs=epochs,
        grad_accumulation_steps=grad_accumulation_steps,
        use_amp=use_amp,
    )


class _ConstantPartial:
    """Mimics a hydra _partial_ scheduler with a .func attribute."""

    func = torch.optim.lr_scheduler.ConstantLR

    def __call__(self, optimizer, **kwargs):
        return torch.optim.lr_scheduler.ConstantLR(
            optimizer, factor=1.0, total_iters=0
        )


def params_of(trainer):
    return [p.detach().clone() for p in trainer.nnp.module.parameters()]


def max_abs_diff(a, b):
    return max((x - y).abs().max().item() for x, y in zip(a, b))


def main() -> int:
    for key, default in (
        ("MASTER_ADDR", "127.0.0.1"),
        ("MASTER_PORT", "29571"),
        ("RANK", "0"),
        ("WORLD_SIZE", "1"),
        ("LOCAL_RANK", "0"),
    ):
        os.environ.setdefault(key, default)

    if not torch.cuda.is_available():
        print("SKIP: needs a CUDA device (GOLFTrainer wraps the model in DDP)")
        return 0

    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    accum = 4
    micro_bs = 2
    molecules = [make_crystal(seed=s) for s in range(accum * micro_bs)]
    micro_batches = [
        Batch.from_data_list(molecules[i * micro_bs : (i + 1) * micro_bs])
        for i in range(accum)
    ]
    full_batch = Batch.from_data_list(molecules)

    torch.manual_seed(0)
    reference_model = EquiformerV3MVE(**MODEL_KWARGS)
    init_state = copy.deepcopy(reference_model.state_dict())

    # --- Run A: accumulate over `accum` micro-batches --------------------
    torch.manual_seed(0)
    model_a = EquiformerV3MVE(**MODEL_KWARGS)
    model_a.load_state_dict(init_state)
    trainer_a = build_trainer(model_a, accum, steps_per_epoch=accum, epochs=1)
    before = params_of(trainer_a)

    for i, mb in enumerate(micro_batches):
        trainer_a.update(mb.clone())
        moved = max_abs_diff(before, params_of(trainer_a))
        if i < accum - 1:
            assert moved == 0.0, (
                f"weights moved ({moved:.3e}) on micro-batch {i}, before the "
                f"accumulation group closed"
            )
    print(f"PASS  no weight update on the first {accum - 1} micro-batches")

    after_accum = params_of(trainer_a)
    assert max_abs_diff(before, after_accum) > 0, "no update at the group boundary"
    assert trainer_a.total_it == 1, f"total_it={trainer_a.total_it}, expected 1"
    print("PASS  single optimizer step at the boundary; total_it counts steps")

    # --- Run B: one step on the concatenated batch -----------------------
    # Uses the well-conditioned stub, so any difference is the accumulation
    # math rather than EquiformerV3's gradient conditioning.
    def run_stub(grad_accum, batches):
        torch.manual_seed(1)
        stub = LinearMVEStub()
        state = copy.deepcopy(stub.state_dict())
        torch.manual_seed(1)
        stub = LinearMVEStub()
        stub.load_state_dict(state)
        trainer = build_trainer(stub, grad_accum, max(1, len(batches)), 1)
        start = params_of(trainer)
        for b in batches:
            trainer.update(b.clone())
        return start, params_of(trainer), trainer

    start_a, stub_accum, t_a = run_stub(accum, micro_batches)
    start_b, stub_full, t_b = run_stub(1, [full_batch])
    assert max_abs_diff(start_a, start_b) == 0, "stub inits differ"

    step_size = max_abs_diff(start_b, stub_full)
    diff = max_abs_diff(stub_accum, stub_full)
    rel = diff / step_size
    print(
        f"      stub: max|dparam| diff={diff:.3e}, step={step_size:.3e} "
        f"(relative {rel:.2e})"
    )
    assert step_size > 0, "the full-batch step did not move the weights"
    assert rel < 1e-5, (
        f"accumulated update differs from the full-batch update by {rel:.2e} "
        "relative to the step size; the loss is probably not scaled by "
        "grad_accumulation_steps"
    )
    assert t_a.total_it == 1 and t_b.total_it == 1, (t_a.total_it, t_b.total_it)
    print(
        f"PASS  {accum} accumulated micro-batches == one batch of "
        f"{accum * micro_bs} (exact, well-conditioned model)"
    )

    # Same comparison at the gradient level, plus a negative control: driving
    # _forward_backward with grad_accumulation_steps=1 over the same micro-
    # batches skips the 1/N scaling, which must be plainly detectable.
    def stub_grads(grad_accum, batches):
        torch.manual_seed(1)
        stub = LinearMVEStub()
        trainer = build_trainer(stub, grad_accum, max(1, len(batches)), 1)
        trainer.optimizer.zero_grad(set_to_none=True)
        for b in batches:
            # update() is what moves the batch to the device; going straight to
            # _forward_backward means doing it here.
            trainer._forward_backward(b.clone().to(trainer.local_rank))
        return [
            p.grad.detach().clone()
            for p in trainer.nnp.module.parameters()
            if p.grad is not None
        ]

    g_accum = stub_grads(accum, micro_batches)
    g_full = stub_grads(1, [full_batch])
    g_unscaled = stub_grads(1, micro_batches)
    gscale = max(g.abs().max().item() for g in g_full)

    grel = max_abs_diff(g_accum, g_full) / gscale
    wrong_rel = max_abs_diff(g_unscaled, g_full) / gscale
    print(
        f"      gradient: accumulated vs full = {grel:.2e}, "
        f"unscaled (negative control) = {wrong_rel:.2e}"
    )
    assert grel < 1e-5, f"accumulated gradient differs by {grel:.2e}"
    assert wrong_rel > 0.1, (
        "the negative control did not diverge, so this test could not detect a "
        "missing 1/N loss scaling"
    )
    print("PASS  accumulated gradient == full-batch gradient; unscaled is caught")

    # EquiformerV3 is deliberately not used for the equality claim above: at
    # random init with avg_num_nodes=1 its parameter gradients are ~1e2 and
    # built from large cancelling terms, so the ~4e-7 float32 difference between
    # batch layouts is amplified to percent level. Record the real-model number
    # rather than asserting on it.
    torch.manual_seed(0)
    model_b = EquiformerV3MVE(**MODEL_KWARGS)
    model_b.load_state_dict(init_state)
    trainer_b = build_trainer(model_b, 1, steps_per_epoch=1, epochs=1)
    trainer_b.update(full_batch.clone())
    after_full = params_of(trainer_b)

    real_diff = max_abs_diff(after_accum, after_full)
    real_step = max_abs_diff(before, after_full)
    print(
        f"      (EquiformerV3, for reference: relative "
        f"{real_diff / real_step:.2e} — float32 conditioning, not accumulation)"
    )

    # --- Scheduler horizon is in optimizer steps, not batches ------------
    for batches, steps, expected in ((100, 4, 25), (10, 4, 3), (3, 4, 1), (7, 1, 7)):
        t = trainer_a.grad_accumulation_steps
        trainer_a.grad_accumulation_steps = steps
        got = trainer_a._to_optimizer_steps(batches)
        trainer_a.grad_accumulation_steps = t
        assert got == expected, f"{batches} batches / {steps} -> {got}, want {expected}"
    print("PASS  _to_optimizer_steps rounds up and never returns 0")

    # OneCycleLR must not be steppable past its horizon.
    onecycle = torch.optim.lr_scheduler.OneCycleLR(
        trainer_b.optimizer, max_lr=1e-3, total_steps=trainer_a._to_optimizer_steps(10)
    )
    assert onecycle.total_steps == 3, onecycle.total_steps
    print("PASS  OneCycleLR horizon built from optimizer steps (10 batches/4 -> 3)")

    # --- AMP (direct-force models only) ----------------------------------
    # The guard must fire for gradient forces: EquiformerV3MVE is built here
    # with direct_prediction=False.
    try:
        build_trainer_amp(model_a, 1, 1, 1, use_amp=True)
        raise AssertionError("AMP was accepted for a gradient-force model")
    except ValueError as err:
        assert "direct_prediction" in str(err), err
    print("PASS  AMP refused for direct_prediction=False (double backward)")

    # A direct-force model is accepted, and the scaler is live.
    torch.manual_seed(0)
    direct_model = EquiformerV3MVE(**{**MODEL_KWARGS, "direct_prediction": True})
    t_amp = build_trainer_amp(direct_model, accum, accum, 1, use_amp=True)
    assert t_amp.scaler.is_enabled(), "GradScaler inactive with fp16 AMP"
    assert t_amp.use_amp
    print(f"PASS  AMP accepted for direct forces (initial scale {t_amp.scaler.get_scale():.0f})")

    # It has to actually train: run a full accumulation group and check the
    # weights moved, the loss is finite, and autocast really engaged.
    before_amp = params_of(t_amp)
    saw_half = {}

    def _record_dtype(_m, _inp, out):
        saw_half["forces"] = out["forces"].dtype

    handle = t_amp.nnp.module.register_forward_hook(_record_dtype)
    # GradScaler starts at 2^16 and halves on the first overflow, so the opening
    # optimizer steps are legitimately skipped until the scale settles. Run
    # several accumulation groups and require that training gets going.
    metrics = {}
    max_groups = 12
    for group in range(max_groups):
        for mb in micro_batches:
            metrics = t_amp.update(mb.clone())
        if max_abs_diff(before_amp, params_of(t_amp)) > 0:
            break
    handle.remove()

    assert saw_half.get("forces") == torch.float16, (
        f"forward ran in {saw_half.get('forces')}, expected float16 under autocast"
    )
    moved = max_abs_diff(before_amp, params_of(t_amp))
    assert moved > 0, (
        f"no AMP step landed in {max_groups} accumulation groups; scale is "
        f"{t_amp.scaler.get_scale():.0f} after {t_amp._skipped_steps} skips"
    )
    assert math.isfinite(metrics["train/loss"]), metrics["train/loss"]
    assert "amp/grad_scale" in metrics and "amp/skipped_steps" in metrics
    # A skipped step must not advance the training counters.
    assert t_amp.total_it == (group + 1) - t_amp._skipped_steps, (
        f"total_it={t_amp.total_it}, groups={group + 1}, "
        f"skipped={t_amp._skipped_steps}"
    )
    print(
        f"PASS  AMP trains under accumulation: max|dparam|={moved:.3e}, "
        f"loss={metrics['train/loss']:.4f}, {t_amp._skipped_steps} skipped "
        f"(scale backoff) of {group + 1} groups, scale now "
        f"{t_amp.scaler.get_scale():.0f}"
    )

    # Clipping must see real gradient units, i.e. gradients are unscaled first.
    # With a scale of ~65536 an unscaled grad_norm would be astronomically large.
    assert metrics["grad_norm"] < 1e4, (
        f"grad_norm {metrics['grad_norm']:.3e} looks like it still carries the "
        f"AMP loss scale ({t_amp.scaler.get_scale():.0f})"
    )
    print(f"PASS  gradients unscaled before clipping (grad_norm={metrics['grad_norm']:.3f})")

    print("\nAll checks passed.")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
