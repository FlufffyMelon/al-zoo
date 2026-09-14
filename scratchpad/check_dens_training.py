"""Does the DeNS head actually learn from a warm start at coefficient 10?

At the warm-start point the DeNS term barely touches the trunk (its head is at
initialisation), so check_dens_balance.py cannot say whether upstream's
coefficient leaves it dead on arrival. This trains for real: GOLFTrainer built
from train_baseline_equiformer_v3_mve_stress_parity_dens.yaml, warm-started
from the epoch-70 stress checkpoint, on real MPTrj batches at the config's peak
learning rate, and reports the DeNS losses over windows.

The yardstick is the no-skill level. A head that predicts zero noise scores
E|N(0, I_3)| = 2*sqrt(2/pi) = 1.596 on dens_loss; falling well below it means
the model is recovering the displacement from the geometry and the encoded
forces, not just shrinking its output.

    torchrun --nproc_per_node=1 scratchpad/check_dens_training.py

CONFIG=train_baseline_equiformer_v3_mve_stress_parity runs the same loop with
DeNS off, on the same batches -- the control for anything DeNS appears to do.

**This is not an accuracy test, and it damages the warm start.** It trains at
batch 2 with no accumulation (the real configs reach 256), at the peak learning
rate with no warmup. That wrecks any converged checkpoint regardless of loss
balance. Measured on 400 held-out MPTrj frames, eval mode, after 1500 steps
from the epoch-70 stress checkpoint (23.7 meV/atom, 0.0545 eV/A, 0.00171 eV/A^3):

    old stress config (MSE / NLL x0.01 / MSE x1e4)   138.2 meV/atom  0.0776  0.00780
    parity                                           120.6 meV/atom  0.0777  0.00642
    parity + DeNS                                    128.9 meV/atom  0.0696  0.00849

All three degrade by the same order; the config that produced the checkpoint is
the worst on energy. Compare runs of this script with each other, never with the
warm start, and do not rank configs on it -- the differences above are within
what one noisy batch-2 run resolves. What it does establish is that a config
trains end to end and whether the DeNS head learns.
"""
import math, os, sys, time

sys.path.insert(0, os.path.expanduser("~/al-zoo"))

import numpy as np
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader

from GOLF.GOLF_actor import ActorMVE
from GOLF.data import AseLmdbDataset
from GOLF.models import EquiformerV3MVE
from GOLF.train import GOLFTrainer
from GOLF.utils.training_utils import load_checkpoint_with_remapping

REPO = os.path.expanduser("~/al-zoo")
DB = os.path.expanduser("~/equiformer_v3/mptrj/aselmdb_uncorrected_total_energy")
CKPT = os.environ.get("CKPT", os.path.expanduser(
    "~/al-zoo/results/baseline_equiformer_v3_mve_stress_mptrj_2026_09_03_10_09_28_42/full_cp_epoch_70_nnp"))
STEPS = int(os.environ.get("STEPS", "1500"))
WINDOW = int(os.environ.get("WINDOW", "150"))
NO_SKILL = 2 * math.sqrt(2 / math.pi)

dist.init_process_group("nccl")
torch.cuda.set_device(0)
if not OmegaConf.has_resolver("to_int"):
    OmegaConf.register_new_resolver("to_int", lambda x: int(x))
with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.2"):
    cfg = compose(config_name=os.environ.get("CONFIG", "train_baseline_equiformer_v3_mve_stress_parity_dens"),
                  overrides=[f"db_path={DB}", f"eval_db_path={DB}"], return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    mc = OmegaConf.to_container(cfg.model, resolve=True)
    tr = OmegaConf.to_container(cfg.trainer, resolve=True)
mc.pop("_target_")

torch.manual_seed(0)
model = EquiformerV3MVE(**mc)
load_checkpoint_with_remapping(model, CKPT, map_location="cpu", verbose=False)
opt = tr["optimizer"]


class _Constant:
    func = torch.optim.lr_scheduler.ConstantLR
    def __call__(self, optimizer, **kw):
        return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=0)


trainer = GOLFTrainer(
    nnp=ActorMVE(nnp=model, forces_norm_limit=None, device=0),
    optimizer=lambda p: torch.optim.AdamW(p, lr=opt["lr"], weight_decay=opt["weight_decay"],
                                          betas=tuple(opt["betas"]), eps=opt["eps"]),
    lr_scheduler=_Constant(),
    energy_loss=instantiate(OmegaConf.create(tr["energy_loss"])),
    force_loss=instantiate(OmegaConf.create(tr["force_loss"])),
    stress_loss=instantiate(OmegaConf.create(tr["stress_loss"])),
    energy_loss_coef=tr["energy_loss_coef"], force_loss_coef=tr["force_loss_coef"],
    stress_loss_coef=tr["stress_loss_coef"], batch_size=2, clip_value=tr["clip_value"],
    dens=tr.get("dens"),
)
print(f"config {os.environ.get('CONFIG', 'parity_dens (default)')}; lr {opt['lr']} (constant, the config's OneCycle peak), dens {trainer.dens}")

ds = AseLmdbDataset(DB, element_references=True)
rng = np.random.default_rng(0)
idx = [int(i) for i in rng.choice(len(ds), size=12 * STEPS, replace=False)]
data = [d for d in (ds[i] for i in idx) if int(d.natoms) <= 40][: 2 * STEPS]
loader = DataLoader(data, batch_size=2, shuffle=False)

# Held out, disjoint from the training draw. Scored in eval mode, so nothing is
# corrupted and the DeNS modules are skipped: the only fair way to compare a
# DeNS run with one without, since train/energy_loss_MAE on a corrupted step
# scores a moved structure against the clean label.
train_idx = set(idx)
held = [i for i in np.random.default_rng(1).choice(len(ds), size=4000, replace=False) if int(i) not in train_idx]
held = [d for d in (ds[int(i)] for i in held) if int(d.natoms) <= 40][:400]
held_loader = DataLoader(held, batch_size=2, shuffle=False)


def evaluate(label):
    model.eval()
    e_tot, e_atom, f, st, n_atoms = [], [], [], [], 0
    with torch.no_grad():
        for b in held_loader:
            b = b.to("cuda:0")
            out = model.predict(b)
            natoms = torch.bincount(b.batch, minlength=b.num_graphs).float()
            err = (out["energy"].view(-1) - b.energy.view(-1)).abs()
            e_tot.append(err.cpu()); e_atom.append((err / natoms).cpu())
            f.append((out["forces"] - b.forces).abs().mean(dim=-1).cpu())
            st.append((out["stress"] - b.stress.view(out["stress"].shape)).abs().mean(dim=-1).cpu())
    model.train()
    cat = lambda xs: float(torch.cat(xs).mean())
    print(f"  [{label}] held-out, eval mode: energy MAE {cat(e_tot):.4f} eV ({1000 * cat(e_atom):.1f} meV/atom), "
          f"force MAE {cat(f):.4f} eV/A, stress MAE {cat(st):.5f} eV/A^3", flush=True)


evaluate("before training")

keys = ("train/dens_loss", "train/dens_force_loss", "train/force_loss_MAE", "train/energy_loss_MAE", "grad_norm")
window = {k: [] for k in keys}
print(f"\nno-skill dens_loss (predicting zero noise) = {NO_SKILL:.3f}\n")
print(f"{'steps':>11s} {'dens_loss':>10s} {'vs no-skill':>12s} {'dens_force':>11s} {'force MAE':>10s} {'energy MAE':>11s} {'grad_norm':>10s}")
t0 = time.time()
for step, batch in enumerate(loader, start=1):
    m = trainer.update(batch)
    if m.get("train/dens_active", 0) > 0:
        window["train/dens_loss"].append(m["train/dens_loss"])
        window["train/dens_force_loss"].append(m["train/dens_force_loss"])
    for k in ("train/force_loss_MAE", "train/energy_loss_MAE", "grad_norm"):
        window[k].append(m[k])
    if step % WINDOW == 0:
        mean = {k: (np.mean(v) if v else float("nan")) for k, v in window.items()}
        print(f"{step - WINDOW + 1:5d}-{step:<5d} {mean['train/dens_loss']:10.3f} "
              f"{mean['train/dens_loss'] / NO_SKILL:11.2f}x {mean['train/dens_force_loss']:11.3f} "
              f"{mean['train/force_loss_MAE']:10.4f} {mean['train/energy_loss_MAE']:11.4f} {mean['grad_norm']:10.1f}",
              flush=True)
        window = {k: [] for k in keys}
    if step >= STEPS:
        break
print(f"\n{step} steps in {time.time() - t0:.0f}s")
evaluate(f"after {step} steps")
dist.destroy_process_group()
