"""Verify DeNS: the corruption, the model's force encoding and denoising head, and the trainer.

Every way this can be wrong is silent -- a model that trains, on the wrong thing:

  * the inactive path is not exactly zero, so turning DeNS on changes the model
    even on batches it never corrupts (and every inference call);
  * the force encoding uses a spherical-harmonic convention that does not match
    the backbone's l=1 readout, which makes the conditioning non-equivariant --
    upstream would still train, just on a broken input;
  * the corruption edits the caller's batch, which in the AL loop means the
    replay buffer's geometry;
  * a structure ends up with every atom corrupted and no force term;
  * a DeNS checkpoint does not load into the plain model used for evaluation.

  * the trainer scores noise predictions as forces, or corrupted stress
    against the clean label;
  * one rank corrupts its batch and another does not, and the two call a
    different set of collectives -- which hangs rather than errors.

Needs a GPU (GOLFTrainer wraps the model in DDP on a CUDA device). The DDP test
only means something on two or more:

    torchrun --nproc_per_node=2 scripts/test_dens.py
    torchrun --nproc_per_node=1 scripts/test_dens.py   # skips the mixed-rank test

A collective mismatch hangs instead of failing, so run it under `timeout`.
"""

import dataclasses
import os
import sys
import tempfile

import torch
import torch.distributed as dist
from torch_geometric.data import Batch, Data

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import GOLF.train as golf_train  # noqa: E402
from GOLF.GOLF_actor import ActorMVE  # noqa: E402
from GOLF.models import EquiformerV3MVE  # noqa: E402
from GOLF.models.losses import (  # noqa: E402
    DDPLoss,
    L1AtomwiseLoss,
    L1PerAtomLoss,
    NLLLossMVE,
)
from GOLF.train import GOLFTrainer  # noqa: E402
from GOLF.utils.dens import DeNSParams, corrupt_batch  # noqa: E402
from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402

LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
DEVICE = f"cuda:{LOCAL_RANK}"
FAILURES = []

# The stress test's small model, with every dropout pinned to zero: the DeNS
# modules only run in train mode, and the comparisons below need train mode to
# be deterministic. (The backbone defaults attn_weights_drop and drop_path_rate
# to non-zero.)
MODEL_KWARGS = dict(
    use_pbc=True,
    use_pbc_single=True,
    otf_graph=True,
    regress_forces=True,
    regress_stress=True,
    direct_prediction=True,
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
    alpha_drop=0.0,
    attn_mask_rate=0.0,
    attn_weights_drop=0.0,
    value_drop=0.0,
    drop_path_rate=0.0,
    proj_drop=0.0,
    ffn_drop=0.0,
    return_energy_variance=False,
    return_force_variance=True,
)


def check(name, cond, detail=""):
    # Every rank runs every test (the trainer ones all-reduce, so they must);
    # rank 0 reports, and failures from any rank are summed at the end.
    if LOCAL_RANK == 0:
        print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def say(msg):
    if LOCAL_RANK == 0:
        print(msg)


def make_crystal(seed: int, lattice: float = 5.43, zero_force_atoms: int = 0,
                 supercell: int = 2) -> Data:
    """Diamond Si: 2x2x2 conventional-ish supercell (16 atoms) or supercell=1 (2 atoms)."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    frac = torch.cat(
        [(basis + torch.tensor([i, j, k], dtype=torch.float)) / supercell
         for i in range(supercell) for j in range(supercell) for k in range(supercell)],
        dim=0,
    )
    frac = frac + 0.01 * torch.randn(frac.shape, generator=g)
    cell_len = lattice * supercell
    n = frac.shape[0]
    data = Data(z=torch.full((n,), 14, dtype=torch.long), pos=frac * cell_len)
    data.cell = (torch.eye(3) * cell_len).view(1, 3, 3)
    data.pbc = torch.tensor([True, True, True]).view(1, 3)
    data.natoms = torch.tensor([n], dtype=torch.long)
    data.energy = torch.randn(1, generator=g) * 0.1
    # On MPTrj's scale, so the |F| factor in the encoding is realistic.
    data.forces = torch.randn(n, 3, generator=g) * 0.5
    if zero_force_atoms:
        data.forces[:zero_force_atoms] = 0.0
    s = torch.randn(3, 3, generator=g) * 0.02
    data.stress = ((s + s.T) / 2).reshape(1, 9)
    return data


def make_batch(seeds=(0, 1), **kw) -> Batch:
    return Batch.from_data_list([make_crystal(s, **kw) for s in seeds]).to(DEVICE)


def build_pair():
    """A DeNS model and a plain one sharing every weight they have in common."""
    torch.manual_seed(0)
    dens = EquiformerV3MVE(use_dens=True, **MODEL_KWARGS).to(DEVICE)
    plain = EquiformerV3MVE(use_dens=False, **MODEL_KWARGS).to(DEVICE)
    missing, unexpected = plain.load_state_dict(dens.state_dict(), strict=False)
    assert not missing, missing
    return dens, plain


def flagged_but_clean(batch: Batch) -> Batch:
    """A batch marked as DeNS whose masks select nothing."""
    import copy
    b = copy.copy(batch)
    b.noise_mask = torch.zeros(b.pos.shape[0], dtype=torch.bool, device=DEVICE)
    b.dens_batch_mask = torch.zeros(b.num_graphs, dtype=torch.bool, device=DEVICE)
    b.noise_vec = torch.zeros_like(b.pos)
    b.denoising_pos_forward = True
    return b


# ---------------------------------------------------------------------------
# corruption


def test_corruption():
    say("corrupt_batch")
    params = DeNSParams()
    # Mixed sizes. The 2-atom cells are what exercise the exclusion: at
    # corrupt_ratio 0.5 both atoms are hit a quarter of the time, and 2 > 0.75*2.
    # (A 16-atom cell needs 13+ hits, ~1% -- a test built only from those passes
    # or fails by coin flip.) They are also the hardest case for "keeps a clean
    # atom".
    batch = Batch.from_data_list(
        [make_crystal(s, supercell=1) for s in range(48)]
        + [make_crystal(s) for s in range(48, 64)]
    ).to(DEVICE)
    original_pos = batch.pos.clone()
    g = torch.Generator(device="cpu").manual_seed(7)
    out = corrupt_batch(batch, params, generator=g)

    check("input batch untouched", torch.equal(batch.pos, original_pos))
    check("input gains no DeNS fields", getattr(batch, "noise_mask", None) is None)
    check("forces tensor shared, not copied",
          out.forces.data_ptr() == batch.forces.data_ptr())

    moved = (out.pos - original_pos).norm(dim=-1) > 0
    check("exactly the masked atoms moved", torch.equal(moved, out.noise_mask))
    check("noise_vec is zero off the mask",
          bool((out.noise_vec[~out.noise_mask] == 0).all()))
    check("pos = original + noise_vec", torch.allclose(out.pos, original_pos + out.noise_vec))

    atom_to_graph = out.batch
    clean_per_graph = torch.zeros(out.num_graphs, device=DEVICE).index_add_(
        0, atom_to_graph, (~out.noise_mask).float())
    check("every structure keeps a clean atom", bool((clean_per_graph > 0).all()),
          f"min clean atoms {int(clean_per_graph.min())}")

    corrupted_per_graph = torch.zeros(out.num_graphs, device=DEVICE).index_add_(
        0, atom_to_graph, out.noise_mask.float())
    natoms = torch.bincount(atom_to_graph, minlength=out.num_graphs).float()
    check("dens_batch_mask == has corrupted atoms",
          torch.equal(out.dens_batch_mask, corrupted_per_graph > 0))
    check("no structure over strict_max_ratio",
          bool((corrupted_per_graph <= natoms * params.strict_max_ratio).all()))
    excluded = int((~out.dens_batch_mask).sum())
    check("strict ratio excludes some structures (exercised)", excluded > 0,
          f"{excluded}/{out.num_graphs} left clean")

    per_component = out.noise_vec[out.noise_mask]
    std = float(per_component.std())
    check("noise std ~ params.std", abs(std - params.std) < 0.1 * params.std,
          f"measured {std:.4f} vs {params.std}")

    for bad in (dict(strict_max_ratio=1.0), dict(prob=0.0), dict(std=0.0),
                dict(corrupt_ratio=0.0), dict(coefficient=-1.0)):
        try:
            DeNSParams(**bad)
            check(f"rejects {bad}", False)
        except ValueError:
            check(f"rejects {bad}", True)


# ---------------------------------------------------------------------------
# model


def test_refuses_gradient_mode():
    say("model construction")
    try:
        EquiformerV3MVE(use_dens=True, **{**MODEL_KWARGS, "direct_prediction": False,
                                          "regress_stress": False})
        check("refuses use_dens with gradient forces", False)
    except ValueError:
        check("refuses use_dens with gradient forces", True)


def _record_hooks(model):
    """Wrap the two DeNS hooks so a real forward records their inputs and outputs.

    Assigning on the instance shadows the method, and the backbone calls them
    through ``self``, so the wrappers see exactly the tensors a normal forward
    passes.
    """
    rec = {}
    encode, mix = model._dens_encode_forces, model._dens_mix_forces

    def encode_wrap(x, data):
        out = encode(x, data)
        rec["encode"] = (x, out)
        return out

    def mix_wrap(forces, *args):
        out = mix(forces, *args)
        rec["mix"] = (forces, out)
        return out

    model._dens_encode_forces = encode_wrap
    model._dens_mix_forces = mix_wrap
    return rec


def test_inactive_path_is_exactly_zero():
    """With nothing corrupted, DeNS must add exactly zero -- checked where that is exact.

    End-to-end bit-identity cannot be tested: the backbone is not reproducible
    against itself (same model, same input, two forwards differ by up to ~2e-7
    on CUDA and ~1e-7 on CPU, with deterministic algorithms on). So the claim is
    checked at the two hooks, whose arithmetic is exact in IEEE floats
    (x + e*0 == x, f*1 + d*0 == f), and the end-to-end outputs are held to the
    measured plain-vs-plain noise floor.
    """
    say("inactive path")
    batch = make_batch()

    for label, make in (("clean batch", lambda: batch.clone()),
                        ("all-false mask", lambda: flagged_but_clean(batch.clone()))):
        dens, _ = build_pair()
        dens.train()
        rec = _record_hooks(dens)
        with torch.no_grad():
            dens.predict(make())
        x_in, x_out = rec["encode"]
        f_in, f_out = rec["mix"]
        check(f"train, {label}: encoding adds exactly zero", torch.equal(x_in, x_out))
        check(f"train, {label}: mixing returns the force head exactly", torch.equal(f_in, f_out))
        # ...while the modules still ran, which DDP needs on every rank every step.
        check(f"train, {label}: DeNS modules ran (DDP sees their parameters)",
              x_out is not x_in and f_out is not f_in)

    dens, _ = build_pair()
    dens.eval()
    rec = _record_hooks(dens)
    with torch.no_grad():
        dens.predict(batch.clone())
    check("eval: both hooks skipped outright (no extra attention block at inference)",
          rec["encode"][1] is rec["encode"][0] and rec["mix"][1] is rec["mix"][0])

    # End to end, against the noise floor rather than bit-identity.
    dens, plain = build_pair()
    dens.train()
    plain.train()
    with torch.no_grad():
        a = plain.predict(batch.clone())
        b = plain.predict(batch.clone())
        c = dens.predict(batch.clone())
    for key in ("energy", "forces", "stress"):
        floor = float((a[key] - b[key]).abs().max())
        diff = float((a[key] - c[key]).abs().max())
        check(f"end to end: {key} within plain-vs-plain noise", diff <= 10 * floor + 1e-6,
              f"DeNS {diff:.1e} vs noise {floor:.1e}")


def test_active_path_changes_corrupted_atoms():
    say("active path")
    dens, _ = build_pair()
    dens.train()
    batch = make_batch()
    g = torch.Generator(device="cpu").manual_seed(3)
    corrupted = corrupt_batch(batch, DeNSParams(), generator=g)
    with torch.no_grad():
        out = dens.predict(corrupted)
        # Same noisy geometry with the masks cleared: pure force head output.
        head_only = dens.predict(flagged_but_clean(corrupted))
    m = corrupted.noise_mask
    check("corrupted atoms read the denoising head",
          not torch.allclose(out["forces"][m], head_only["forces"][m]))
    check("outputs finite", bool(torch.isfinite(out["forces"]).all()))


def test_zero_force_atoms():
    say("zero-force atoms")
    dens, _ = build_pair()
    dens.train()
    batch = make_batch(zero_force_atoms=8)
    b = flagged_but_clean(batch)
    b.noise_mask = torch.ones_like(b.noise_mask)  # encode every atom, incl. F = 0
    with torch.no_grad():
        out = dens.predict(b)
    check("F = 0 encodes to finite features (no 0/0 from normalize)",
          bool(torch.isfinite(out["forces"]).all()))


def _random_rotation(seed):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=g))
    q = q * torch.sign(torch.diagonal(r))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _rotated(batch, R, force_permutation=None):
    import copy
    b = copy.copy(batch)
    Rd = R.to(DEVICE)
    b.pos = batch.pos @ Rd.T
    b.cell = batch.cell.view(-1, 3, 3) @ Rd.T
    f = batch.forces @ Rd.T
    b.forces = f if force_permutation is None else f[:, force_permutation]
    return b


def test_equivariance():
    """The denoising output must rotate with the structure and its forces.

    Compares against the plain force head's own equivariance error on the same
    model, since the S2-grid activations make the backbone only approximately
    equivariant. A negative control swaps two force components before encoding,
    which is what a spherical-harmonic ordering that does not match the
    backbone's l=1 readout would amount to; the test is only meaningful if that
    control fails loudly.
    """
    say("equivariance")
    dens, _ = build_pair()
    dens.train()
    batch = make_batch()
    g = torch.Generator(device="cpu").manual_seed(11)
    corrupted = corrupt_batch(batch, DeNSParams(), generator=g)
    m = corrupted.noise_mask
    R = _random_rotation(5).to(DEVICE)

    def rel_err(a_rot, a):
        expected = a @ R.T
        return float((a_rot - expected).norm() / expected.norm())

    with torch.no_grad():
        base = dens.predict(corrupted)["forces"]
        rot = dens.predict(_rotated(corrupted, R))["forces"]
        # Plain head, same model, clean batch: the backbone's own error floor.
        clean_base = dens.predict(flagged_but_clean(batch))["forces"]
        clean_rot = dens.predict(flagged_but_clean(_rotated(batch, R)))["forces"]
        # Negative control: encode (Fy, Fx, Fz) instead of (Fx, Fy, Fz).
        swap = [1, 0, 2]
        bad = copy_with_forces(corrupted, corrupted.forces[:, swap])
        bad_base = dens.predict(bad)["forces"]
        bad_rot = dens.predict(_rotated(corrupted, R, force_permutation=swap))["forces"]

    floor = rel_err(clean_rot, clean_base)
    dens_err = rel_err(rot[m], base[m])
    control = rel_err(bad_rot[m], bad_base[m])
    say(f"      rel. error: force head floor {floor:.2e} | denoising {dens_err:.2e} "
          f"| swapped-component control {control:.2e}")
    check("denoising output is as equivariant as the force head",
          dens_err < max(3 * floor, 1e-4), f"{dens_err:.2e} vs floor {floor:.2e}")
    check("control detects a mis-ordered encoding",
          control > 10 * max(dens_err, 1e-6), f"{control:.2e} vs {dens_err:.2e}")


def copy_with_forces(batch, forces):
    import copy
    b = copy.copy(batch)
    b.forces = forces
    return b


def test_checkpoint_cross_loading():
    say("checkpoints")
    dens, plain = build_pair()
    dens_keys = {k for k in dens.state_dict() if k.startswith(("force_embedding.", "dens_block."))}
    check("DeNS adds parameters", len(dens_keys) > 0, f"{len(dens_keys)} tensors")

    with tempfile.TemporaryDirectory() as tmp:
        # GOLF checkpoints carry the actor's `nnp.` prefix.
        path = os.path.join(tmp, "light_cp_nnp")
        torch.save({f"nnp.{k}": v for k, v in dens.state_dict().items()}, path)
        fresh_plain = EquiformerV3MVE(use_dens=False, **MODEL_KWARGS).to(DEVICE)
        load_checkpoint_with_remapping(fresh_plain, path, map_location=DEVICE, verbose=False)
        same = all(torch.equal(fresh_plain.state_dict()[k], dens.state_dict()[k])
                   for k in fresh_plain.state_dict())
        check("DeNS checkpoint -> plain model: every shared tensor loads", same)

        path = os.path.join(tmp, "plain_nnp")
        torch.save({f"nnp.{k}": v for k, v in plain.state_dict().items()}, path)
        torch.manual_seed(123)
        fresh_dens = EquiformerV3MVE(use_dens=True, **MODEL_KWARGS).to(DEVICE)
        before = {k: v.clone() for k, v in fresh_dens.state_dict().items() if k in dens_keys}
        load_checkpoint_with_remapping(fresh_dens, path, map_location=DEVICE, verbose=False)
        kept = all(torch.equal(fresh_dens.state_dict()[k], before[k]) for k in dens_keys)
        check("plain checkpoint -> DeNS model: DeNS modules keep their init", kept)


# ---------------------------------------------------------------------------
# trainer


class _ConstantPartial:
    """Mimics a hydra _partial_ scheduler with a .func attribute."""

    func = torch.optim.lr_scheduler.ConstantLR

    def __call__(self, optimizer, **kwargs):
        return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=0)


class _Recorder(torch.nn.Module):
    """Wraps a loss and keeps the last (pred, target) it was called with."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.last = None

    def forward(self, pred, target, batch, **kw):
        self.last = (pred.detach(), target.detach())
        return self.inner(pred, target, batch, **kw)


def build_trainer(model, dens=None):
    """The parity config's losses and weights, on the small test model."""
    actor = ActorMVE(nnp=model, forces_norm_limit=None, device=LOCAL_RANK)
    return GOLFTrainer(
        nnp=actor,
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
        lr_scheduler=_ConstantPartial(),
        energy_loss=DDPLoss(loss=L1PerAtomLoss(), reduction="mean"),
        force_loss=DDPLoss(loss=NLLLossMVE(), reduction="mean"),
        stress_loss=DDPLoss(loss=L1AtomwiseLoss(), reduction="mean"),
        energy_loss_coef=20.0,
        force_loss_coef=6.0,
        stress_loss_coef=5.0,
        batch_size=2,
        clip_value=2000.0,
        dens=dens,
    )


def fresh_model(use_dens=True):
    torch.manual_seed(0)
    return EquiformerV3MVE(use_dens=use_dens, **MODEL_KWARGS)


def test_trainer_validation():
    say("trainer construction")
    try:
        build_trainer(fresh_model(use_dens=False), dens={})
        check("refuses trainer.dens on a model without DeNS modules", False)
    except ValueError:
        check("refuses trainer.dens on a model without DeNS modules", True)
    try:
        build_trainer(fresh_model(), dens={"strict_max_ratio": 1.0})
        check("rejects invalid dens params at construction", False)
    except ValueError:
        check("rejects invalid dens params at construction", True)
    t = build_trainer(fresh_model(), dens={"prob": 0.3})
    check("unset dens params take upstream's defaults",
          t.dens == DeNSParams(prob=0.3), f"{t.dens}")


def test_dens_loss_target():
    """The hybrid loss, term by term, against upstream's formula."""
    say("hybrid loss")
    trainer = build_trainer(fresh_model(), dens={})
    d = trainer.dens
    g = torch.Generator(device="cpu").manual_seed(21)
    b = corrupt_batch(make_batch(), d, generator=g)
    m = b.noise_mask
    n_all = b.pos.shape[0]
    noise_target = b.noise_vec / d.std

    exact = torch.where(m.view(-1, 1), noise_target, b.forces)
    loss, den, frc = (float(x) for x in trainer._dens_hybrid_loss(exact, b, active=True))
    check("exact prediction: every term zero", max(abs(loss), abs(den), abs(frc)) < 1e-6,
          f"{loss:.1e} {den:.1e} {frc:.1e}")

    # Wrong sign on the corrupted atoms only.
    pred = exact.clone()
    pred[m] = -noise_target[m]
    loss, den, frc = (float(x) for x in trainer._dens_hybrid_loss(pred, b, active=True))
    per_atom = 2 * noise_target[m].norm(dim=-1)
    check("flipped noise: denoising MAE = 2 |noise/std|",
          abs(den - float(per_atom.mean())) < 1e-4 * float(per_atom.mean()),
          f"{den:.4f} vs {float(per_atom.mean()):.4f}")
    check("...force MAE on clean atoms untouched", abs(frc) < 1e-6, f"{frc:.1e}")
    want = d.coefficient * float(per_atom.sum()) / n_all
    check("...loss = coefficient * sum / all atoms (upstream's mean)", abs(loss - want) < 1e-4 * want,
          f"{loss:.4f} vs {want:.4f}")
    check("target is O(1) in units of std", 1.0 < float(per_atom.mean()) / 2 < 2.5,
          f"{float(per_atom.mean()) / 2:.3f}")

    # A force error on the clean atoms only.
    pred = exact.clone()
    delta = torch.tensor([0.3, -0.4, 0.0], device=DEVICE)  # |delta| = 0.5 eV/A
    pred[~m] = pred[~m] + delta
    loss, den, frc = (float(x) for x in trainer._dens_hybrid_loss(pred, b, active=True))
    check("clean-atom force error: force MAE = |delta|", abs(frc - 0.5) < 1e-5, f"{frc:.5f}")
    want = d.force_coefficient * 0.5 * int((~m).sum()) / n_all
    check("...weighted by force_coefficient", abs(loss - want) < 1e-4 * want, f"{loss:.4f} vs {want:.4f}")

    zeros = [float(x) for x in trainer._dens_hybrid_loss(torch.zeros_like(b.pos), b, active=False)]
    check("inactive step: all zero, not 0/0", zeros == [0.0, 0.0, 0.0], f"{zeros}")


def _variance_grad_norm(trainer):
    head = trainer.nnp.module.nnp.force_variance_nn
    return float(sum(p.grad.abs().sum() for p in head.parameters() if p.grad is not None))


def test_variance_head_isolation():
    """NLL, and so the variance head, must see clean batches only.

    On a corrupted batch the clean atoms' labels are off by what the moved
    neighbours changed; scoring them with the NLL trains the variance head to
    call that mismatch uncertainty. So its gradient must be exactly zero there
    -- present (DDP needs it) but zero -- and real on a clean step.
    """
    say("variance head isolation")
    for label, prob, want_zero in (("corrupted step", 1.0, True), ("clean step", 1e-12, False)):
        trainer = build_trainer(fresh_model(), dens={"prob": prob})
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer._forward_backward(make_batch())
        head = trainer.nnp.module.nnp.force_variance_nn
        has_grads = all(p.grad is not None for p in head.parameters())
        total = _variance_grad_norm(trainer)
        if want_zero:
            check(f"{label}: variance head in the graph (DDP)", has_grads)
            check(f"{label}: variance head gradient exactly zero", total == 0.0, f"{total:.3e}")
        else:
            check(f"{label}: variance head trained by the NLL", has_grads and total > 0.0, f"{total:.3e}")
        force_head = trainer.nnp.module.nnp.force_block
        fg = float(sum(p.grad.abs().sum() for p in force_head.parameters() if p.grad is not None))
        check(f"{label}: force head still trained", fg > 0.0, f"{fg:.3e}")


def test_dens_step_routing():
    """One real update: which atoms and structures each loss term sees."""
    say("trainer step")
    trainer = build_trainer(fresh_model(), dens={"prob": 1.0})
    force_rec = _Recorder(trainer.force_loss)
    stress_rec = _Recorder(trainer.stress_loss)
    trainer.force_loss, trainer.stress_loss = force_rec, stress_rec

    seen = {}
    original = golf_train.corrupt_batch

    def recording_corrupt(batch, params, generator=None):
        out = original(batch, params, generator=generator)
        seen["batch"] = out
        return out

    golf_train.corrupt_batch = recording_corrupt
    try:
        batch = make_batch()
        pos_before = batch.pos.clone()
        embedding_before = trainer.nnp.module.nnp.force_embedding.weight.detach().clone()
        dens_head_before = [p.detach().clone() for p in trainer.nnp.module.nnp.dens_block.parameters()]
        metrics = trainer.update(batch)
    finally:
        golf_train.corrupt_batch = original

    b = seen["batch"]
    clean = ~b.noise_mask
    check("step was a DeNS step", bool(b.denoising_pos_forward))
    check("caller's batch keeps its clean geometry", torch.equal(batch.pos, pos_before))

    pred_f, target_f = force_rec.last
    check("force loss (logged only) evaluated on exactly the clean atoms",
          pred_f.shape[0] == int(clean.sum()), f"{pred_f.shape[0]} of {b.pos.shape[0]} atoms")
    check("...against their force labels", torch.equal(target_f, b.forces[clean].detach()))

    pred_s, target_s = stress_rec.last
    dm = b.dens_batch_mask
    label = b.stress.view(pred_s.shape)
    check("stress target on corrupted structures = detached prediction",
          torch.equal(target_s[dm], pred_s[dm]))
    check("stress target on clean structures = label", torch.equal(target_s[~dm], label[~dm]))

    check("train/dens_loss logged, positive", metrics.get("train/dens_loss", 0) > 0,
          f"{metrics.get('train/dens_loss')}")
    check("train/dens_force_loss logged, positive", metrics.get("train/dens_force_loss", 0) > 0,
          f"{metrics.get('train/dens_force_loss')}")
    check("train/dens_active = 1 with prob 1", metrics.get("train/dens_active") == 1.0,
          f"{metrics.get('train/dens_active')}")
    fmae = metrics.get("train/force_loss_MAE")
    check("train/force_loss_MAE finite", fmae is not None and fmae == fmae, f"{fmae}")

    moved = not torch.equal(trainer.nnp.module.nnp.force_embedding.weight, embedding_before)
    check("force_embedding receives gradient", moved)
    head_moved = any(not torch.equal(p, q) for p, q in
                     zip(trainer.nnp.module.nnp.dens_block.parameters(), dens_head_before))
    check("dens_block receives gradient", head_moved)


def test_force_mae_excludes_noise_predictions():
    """The logged force MAE must ignore corrupted atoms' outputs entirely.

    Scale the denoising head's output to something absurd: if corrupted atoms
    leak into train/force_loss_MAE, the metric explodes.
    """
    say("logged metrics")
    trainer = build_trainer(fresh_model(), dens={"prob": 1.0})
    model = trainer.nnp.module.nnp
    mix = model._dens_mix_forces

    def huge_noise_prediction(forces, *args):
        out = mix(forces, *args)
        data = args[-1]
        mask = model._dens_noise_mask(data, forces.shape[0], forces.device).view(-1, 1)
        return torch.where(mask, out + 1.0e6, out)

    model._dens_mix_forces = huge_noise_prediction
    metrics = trainer.update(make_batch())
    fmae = metrics["train/force_loss_MAE"]
    check("force MAE unaffected by a 1e6 noise prediction", fmae < 1.0e3, f"{fmae:.3g}")


def _param_checksum(module):
    return torch.stack([p.detach().double().sum() for p in module.parameters()]).sum()


def test_ddp_mixed_ranks():
    """Rank 0 corrupts every batch, the others never do. Must not hang or diverge."""
    world = dist.get_world_size()
    say(f"DDP, mixed DeNS/clean ranks (world size {world})")
    if world < 2:
        say("  SKIP  needs torchrun --nproc_per_node >= 2")
        return
    # prob must be > 0, so the "never" ranks get a vanishing one.
    prob = 1.0 if LOCAL_RANK == 0 else 1e-12
    trainer = build_trainer(fresh_model(), dens={"prob": prob})

    last = None
    for step in range(4):
        last = trainer.update(make_batch(seeds=(step, step + 1)))

    expected_active = 1.0 / world
    check("completes without a collective mismatch", True)
    check("dens_active = corrupting ranks / world",
          abs(last["train/dens_active"] - expected_active) < 1e-6,
          f"{last['train/dens_active']:.3f} vs {expected_active:.3f}")

    local = _param_checksum(trainer.nnp.module).to(DEVICE)
    gathered = [torch.zeros_like(local) for _ in range(world)]
    dist.all_gather(gathered, local)
    spread = float(max(gathered) - min(gathered))
    check("all ranks hold identical weights after the steps", spread == 0.0,
          f"checksum spread {spread:.3e}")


def main() -> int:
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(LOCAL_RANK)

    test_corruption()
    test_refuses_gradient_mode()
    test_inactive_path_is_exactly_zero()
    test_active_path_changes_corrupted_atoms()
    test_zero_force_atoms()
    test_equivariance()
    test_checkpoint_cross_loading()
    test_trainer_validation()
    test_dens_loss_target()
    test_variance_head_isolation()
    test_dens_step_routing()
    test_force_mae_excludes_noise_predictions()
    test_ddp_mixed_ranks()

    failures = torch.tensor([len(FAILURES)], device=DEVICE)
    dist.all_reduce(failures)
    say("\n" + ("ALL PASS" if int(failures) == 0 else f"FAILED: {FAILURES} (+ other ranks: {int(failures) - len(FAILURES)})"))
    dist.destroy_process_group()
    return 1 if int(failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())
