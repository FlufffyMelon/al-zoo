"""How hard each loss term pulls on the weights once DeNS is on.

dens.coefficient = 10 is copied from upstream on the argument that it transfers:
the DeNS loss (per-atom L2 of prediction - noise/std) and the energy loss it is
balanced against (per_atom_mae) have upstream's forms here, so energy:DeNS =
20:10 should mean the same thing. This checks that argument against the
gradients rather than trusting it.

Builds exactly what train_baseline_equiformer_v3_mve_stress_parity_dens.yaml
builds, warm-started from the epoch-70 stress checkpoint (DeNS modules at their
initialisation -- the realistic start), corrupts real MPTrj batches with
GOLF.utils.dens.corrupt_batch, and reports ||d(term)/d(theta)|| per unit
coefficient for each term, over all parameters and over the shared trunk alone.
The trunk number is the one that matters for "does DeNS shape the
representation the force head reads": head-only gradients do not compete.
"""
import os, sys

sys.path.insert(0, os.path.expanduser("~/al-zoo"))
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader

from GOLF.data import AseLmdbDataset
from GOLF.models import EquiformerV3MVE
from GOLF.utils.dens import DeNSParams, corrupt_batch

REPO = os.path.expanduser("~/al-zoo")
DB = os.path.expanduser("~/equiformer_v3/mptrj/aselmdb_uncorrected_total_energy")
CKPT = os.environ.get("CKPT", os.path.expanduser(
    "~/al-zoo/results/baseline_equiformer_v3_mve_stress_mptrj_2026_09_03_10_09_28_42/"
    "full_cp_epoch_70_nnp"))
NAME = "train_baseline_equiformer_v3_mve_stress_parity_dens"
# Modules that only one term reads. Everything else is the shared trunk.
HEADS = ("energy_block.", "force_block.", "stress_block.", "force_variance_nn.",
         "energy_variance_nn.", "dens_block.", "force_embedding.")

if not OmegaConf.has_resolver("to_int"):
    OmegaConf.register_new_resolver("to_int", lambda x: int(x))
with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.2"):
    cfg = compose(config_name=NAME, overrides=[f"db_path={DB}", f"eval_db_path={DB}"],
                  return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    mc = OmegaConf.to_container(cfg.model, resolve=True)
    tr = OmegaConf.to_container(cfg.trainer, resolve=True)
mc.pop("_target_")

model = EquiformerV3MVE(**mc)
sd = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = {k[len("nnp."):]: v for k, v in sd.items() if k.startswith("nnp.")}
missing, _ = model.load_state_dict(sd, strict=False)
print(f"warm start: {len(sd)} tensors loaded; left at init: "
      f"{sorted({k.split('.')[0] for k in missing})}")
model = model.to("cuda:0").train()

e_loss = instantiate(OmegaConf.create(tr["energy_loss"])).loss
f_loss = instantiate(OmegaConf.create(tr["force_loss"])).loss
s_loss = instantiate(OmegaConf.create(tr["stress_loss"])).loss
params = DeNSParams(**tr["dens"])
ce, cf, cs, cd = tr["energy_loss_coef"], tr["force_loss_coef"], tr["stress_loss_coef"], params.coefficient

ds = AseLmdbDataset(DB, element_references=True)
rng = np.random.default_rng(3)
picks = [ds[int(i)] for i in rng.choice(len(ds), size=128, replace=False)]
picks = [d for d in picks if int(d.natoms) <= 40][:32]

all_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
trunk = [p for n, p in all_params if not n.startswith(HEADS)]
everything = [p for _, p in all_params]


def gnorm(term, group):
    g = torch.autograd.grad(term, group, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((x ** 2).sum() for x in g if x is not None)))


gen = torch.Generator(device="cpu").manual_seed(0)
fc, dc = params.force_coefficient, params.coefficient
clean_rows = {k: [] for k in ("energy", "force")}
dens_rows = {k: [] for k in ("energy", "hybrid_force", "hybrid_dens", "nll_would_be")}
fracs = []
for b in DataLoader(picks, batch_size=2):
    b = b.to("cuda:0")
    # Clean step: what every non-corrupted step optimises.
    out = model.predict(b)
    clean_rows["energy"].append(gnorm(ce * e_loss(out["energy"], b.energy, b.batch).mean(), trunk))
    clean_rows["force"].append(gnorm(cf * f_loss(out["forces"], b.forces, b.batch,
                                                 forces_variance=out["forces_variance"]).mean(), trunk))
    # Corrupted step: upstream's hybrid, as GOLFTrainer._dens_hybrid_loss builds it.
    c = corrupt_batch(b, params, generator=gen)
    if not c.denoising_pos_forward:
        continue
    fracs.append(float(c.noise_mask.float().mean()))
    out = model.predict(c)
    m = c.noise_mask
    n = m.numel()
    err = torch.linalg.vector_norm(
        out["forces"] - torch.where(m.view(-1, 1), c.noise_vec / params.std, c.forces), dim=-1)
    dens_rows["energy"].append(gnorm(ce * e_loss(out["energy"], c.energy, c.batch).mean(), trunk))
    dens_rows["hybrid_force"].append(gnorm(fc * err[~m].sum() / n, trunk))
    dens_rows["hybrid_dens"].append(gnorm(dc * err[m].sum() / n, trunk))
    # What the NLL would have pulled with on the same step -- the design that was rejected.
    keep = ~m
    dens_rows["nll_would_be"].append(gnorm(cf * f_loss(out["forces"][keep], c.forces[keep], c.batch[keep],
                                                        forces_variance=out["forces_variance"][keep]).mean(), trunk))

mean = lambda xs: float(np.mean(xs))
E_clean, F_clean = mean(clean_rows["energy"]), mean(clean_rows["force"])
E_dens, F_hyb, D_hyb, F_nll = (mean(dens_rows[k]) for k in ("energy", "hybrid_force", "hybrid_dens", "nll_would_be"))
print(f"\n{len(fracs)} corrupted MPTrj batches (natoms <= 40), {100 * np.mean(fracs):.0f}% of atoms corrupted")
print("trunk gradient norm of each term, at the configured coefficients\n")
print(f"  clean step       energy x{ce:<4g} {E_clean:8.1f}   force NLL x{cf:<3g}            {F_clean:8.1f}   force/energy {F_clean / E_clean:5.2f}")
print(f"  corrupted step   energy x{ce:<4g} {E_dens:8.1f}   hybrid force x{fc:<3g}         {F_hyb:8.1f}   force/energy {F_hyb / E_dens:5.2f}")
print(f"                                      hybrid DeNS  x{dc:<3g}         {D_hyb:8.1f}   DeNS/energy  {D_hyb / E_dens:5.2f}")
print(f"  (rejected)       NLL on corrupted step's clean atoms x{cf:<3g}  {F_nll:8.1f}   force/energy {F_nll / E_dens:5.2f}")
print(f"\nforce pull, corrupted vs clean step: hybrid {F_hyb / F_clean:.2f}x   (NLL would be {F_nll / F_clean:.2f}x)")
print(f"upstream's hybrid halves the force weight on a corrupted step by construction (clean atoms are ~half the")
print(f"mean), so ~{1 - np.mean(fracs):.2f}x is the faithful target, not 1.0x.")
