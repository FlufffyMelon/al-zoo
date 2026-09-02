"""Verify the stress path: labels in, stress loss out, gradients into the head.

Covers what `train_baseline_equiformer_v3_mve_stress.yaml` relies on and what
nothing else exercises:

  * ``ActorMVE`` forwards the model's stress (the 4-tuple contract has no room
    for it, so a stress model is read through ``predict``);
  * ``GOLFTrainer`` adds the stress term, logs it, and moves ``stress_block``;
  * the two ways stress can be missing are named rather than a bare KeyError;
  * ``AseLmdbDataset`` emits [1, 9] stress that batches to [batch_size, 9]
    (only with --db-path, which needs a materials database).

Needs one GPU (GOLFTrainer wraps the model in DDP on a CUDA device):

    torchrun --nproc_per_node=1 scripts/test_stress_training.py
    torchrun --nproc_per_node=1 scripts/test_stress_training.py --db-path <mptrj>
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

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
    regress_stress=True,
    # The stress head only exists in direct mode; see the model config.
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
    return_energy_variance=False,
    return_force_variance=True,
)


def make_crystal(seed: int, with_stress: bool = True, lattice: float = 5.43) -> Data:
    g = torch.Generator().manual_seed(seed)
    basis = torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    frac = torch.cat(
        [
            (basis + torch.tensor([i, j, k], dtype=torch.float)) / 2
            for i in range(2)
            for j in range(2)
            for k in range(2)
        ],
        dim=0,
    )
    frac = frac + 0.01 * torch.randn(frac.shape, generator=g)
    cell_len = lattice * 2

    n = frac.shape[0]
    data = Data(z=torch.full((n,), 14, dtype=torch.long), pos=frac * cell_len)
    data.cell = (torch.eye(3) * cell_len).view(1, 3, 3)
    data.pbc = torch.tensor([True, True, True]).view(1, 3)
    data.natoms = torch.tensor([n], dtype=torch.long)
    data.energy = torch.randn(1, generator=g) * 0.1
    data.forces = torch.randn(n, 3, generator=g) * 0.01
    if with_stress:
        # Symmetric, and on MPTrj's scale (rms ~2e-2 eV/Angstrom^3).
        s = torch.randn(3, 3, generator=g) * 0.02
        data.stress = ((s + s.T) / 2).reshape(1, 9)
    return data


class _ConstantPartial:
    """Mimics a hydra _partial_ scheduler with a .func attribute."""

    func = torch.optim.lr_scheduler.ConstantLR

    def __call__(self, optimizer, **kwargs):
        return torch.optim.lr_scheduler.ConstantLR(
            optimizer, factor=1.0, total_iters=0
        )


def build_trainer(model, stress_coef=1.0e4, stress_loss=True):
    actor = ActorMVE(nnp=model, forces_norm_limit=None, device=0)
    return GOLFTrainer(
        nnp=actor,
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
        lr_scheduler=_ConstantPartial(),
        energy_loss=DDPLoss(loss=MSELoss(), reduction="mean"),
        force_loss=DDPLoss(loss=NLLLossMVE(), reduction="mean"),
        stress_loss=DDPLoss(loss=MSELoss(), reduction="mean") if stress_loss else None,
        energy_loss_coef=1.0,
        force_loss_coef=0.01,
        stress_loss_coef=stress_coef,
        batch_size=2,
        clip_value=100.0,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=None, help="a materials aselmdb")
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(0)

    batch = Batch.from_data_list([make_crystal(i) for i in (1, 2)]).to(0)

    # 1. The actor forwards the stress.
    model = EquiformerV3MVE(**MODEL_KWARGS).to(0)
    actor = ActorMVE(nnp=model, forces_norm_limit=None, device=0)
    output = actor(batch, train=True)
    assert "stress" in output, sorted(output)
    assert output["stress"].shape == (2, 9), output["stress"].shape
    print(f"PASS  ActorMVE emits stress {tuple(output['stress'].shape)}")

    # A stress-free model must not start reporting one.
    plain = EquiformerV3MVE(**{**MODEL_KWARGS, "regress_stress": False}).to(0)
    plain_out = ActorMVE(nnp=plain, forces_norm_limit=None, device=0)(batch, train=True)
    assert "stress" not in plain_out, sorted(plain_out)
    print("PASS  regress_stress=False actor is unchanged (no stress key)")

    # 2. The trainer adds the term, logs it, and moves the head.
    torch.manual_seed(0)
    model = EquiformerV3MVE(**MODEL_KWARGS).to(0)
    trainer = build_trainer(model)
    # The head is reachable only through the stress term, so its weights moving
    # is proof the term is in the graph and not merely logged. Compared after
    # the step rather than by reading .grad, which update() has already cleared.
    before = [p.detach().clone() for p in model.stress_block.parameters()]
    metrics = trainer.update(batch.clone())
    for key in ("train/stress_loss", "train/stress_loss_MAE"):
        assert key in metrics, sorted(metrics)
    assert metrics["train/stress_loss"] > 0
    print(
        f"PASS  update() logs stress_loss={metrics['train/stress_loss']:.4e} "
        f"MAE={metrics['train/stress_loss_MAE']:.4e}"
    )

    moved = max(
        float((p.detach() - q).abs().max())
        for p, q in zip(model.stress_block.parameters(), before)
    )
    assert moved > 0, "stress_block did not move: the stress term is not training it"
    print(f"PASS  stress_block weights move (max |dw| = {moved:.4e})")

    # And the total loss really contains it: coefficient 0 must drop it.
    torch.manual_seed(0)
    model_a = EquiformerV3MVE(**MODEL_KWARGS).to(0)
    loss_with = build_trainer(model_a).update(batch.clone())["train/loss"]
    torch.manual_seed(0)
    model_b = EquiformerV3MVE(**MODEL_KWARGS).to(0)
    trainer_b = build_trainer(model_b, stress_coef=0.0)
    loss_without = trainer_b.update(batch.clone())["train/loss"]
    assert loss_with > loss_without, (loss_with, loss_without)
    print(
        f"PASS  stress term enters train/loss ({loss_without:.4f} -> "
        f"{loss_with:.4f} at coef 1e4)"
    )

    # 3. eval() reports it too.
    loader = DataLoader([make_crystal(i) for i in (3, 4, 5, 6)], batch_size=2)
    eval_metrics = trainer.eval(loader)
    for key in ("eval/stress_loss", "eval/stress_mae"):
        assert key in eval_metrics, sorted(eval_metrics)
    print(
        f"PASS  eval() reports stress_loss={eval_metrics['eval/stress_loss']:.4e} "
        f"mae={eval_metrics['eval/stress_mae']:.4e}"
    )

    # 4. Both ways of misconfiguring it are named.
    try:
        build_trainer(EquiformerV3MVE(**{**MODEL_KWARGS, "regress_stress": False}).to(0))
    except ValueError as err:
        assert "regress_stress" in str(err), err
        print("PASS  stress_loss on a stress-free model is refused at construction")
    else:
        raise AssertionError("a stress_loss on a stress-free model was accepted")

    no_labels = Batch.from_data_list(
        [make_crystal(i, with_stress=False) for i in (7, 8)]
    ).to(0)
    torch.manual_seed(0)
    trainer_c = build_trainer(EquiformerV3MVE(**MODEL_KWARGS).to(0))
    try:
        trainer_c.update(no_labels)
    except ValueError as err:
        assert "stress labels" in str(err), err
        print("PASS  a batch without stress labels is named, not a KeyError")
    else:
        raise AssertionError("training proceeded without stress labels")

    # 5. The real dataset, if one was given.
    if args.db_path:
        from GOLF.data import AseLmdbDataset

        ds = AseLmdbDataset(args.db_path, element_references=True)
        assert ds.load_stress, f"{args.db_path} stores no stress"
        sample = ds[0]
        assert sample.stress.shape == (1, 9), sample.stress.shape
        stress_3x3 = sample.stress.view(3, 3)
        assert torch.allclose(stress_3x3, stress_3x3.T, atol=1e-6), stress_3x3
        db_batch = next(iter(DataLoader([ds[i] for i in range(4)], batch_size=4)))
        assert db_batch.stress.shape == (4, 9), db_batch.stress.shape
        print(
            f"PASS  AseLmdbDataset stress: [1, 9] per row, {tuple(db_batch.stress.shape)} "
            f"batched, symmetric, rms {float(db_batch.stress.pow(2).mean().sqrt()):.4e} eV/A^3"
        )

        off = AseLmdbDataset(args.db_path, element_references=True, load_stress=False)
        assert getattr(off[0], "stress", None) is None
        print("PASS  load_stress=False drops the field")

    print("\nALL PASS")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
