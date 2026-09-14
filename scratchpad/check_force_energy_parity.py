"""How large a force coefficient actually puts forces on a par with energy.

Equal coefficients only mean equal weighting when the two losses are on the same
scale. Upstream's are: `per_atom_mae` and `l2mae` are both mean absolute errors,
so 20:20 is a real 1:1. The MVE force loss is a Gaussian NLL,
0.5*log(2*pi*sigma^2) + r^2/(2*sigma^2), which is not an error at all -- it is a
log-likelihood, it goes *negative* once sigma^2 < 1/(2*pi), and its value has no
fixed relation to the force error. Setting force_loss_coef = energy_loss_coef
therefore does not give parity, and the loss values alone cannot say what does.

What can is the gradient: parity that matters is each term pushing on the
weights equally hard. This measures ||d(term)/d(theta)|| per term on real MPTrj
batches and reports the coefficient that equalises them.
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

REPO = os.path.expanduser("~/al-zoo")
DB = os.path.expanduser("~/equiformer_v3/mptrj/aselmdb_uncorrected_total_energy")
CKPT = os.environ.get("CKPT", os.path.expanduser(
    "~/al-zoo/results/baseline_equiformer_v3_mve_stress_mptrj_2026_09_03_10_09_28_42/"
    "full_cp_epoch_70_nnp"))
NAME = "train_baseline_equiformer_v3_mve_stress_parity"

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
model.load_state_dict(sd, strict=False)
model = model.to("cuda:0")
model.train()

e_loss = instantiate(OmegaConf.create(tr["energy_loss"])).loss
f_loss = instantiate(OmegaConf.create(tr["force_loss"])).loss
s_loss = instantiate(OmegaConf.create(tr["stress_loss"])).loss

ds = AseLmdbDataset(DB, element_references=True)
rng = np.random.default_rng(3)
picks = [ds[int(i)] for i in rng.choice(len(ds), size=128, replace=False)]
picks = [d for d in picks if int(d.natoms) <= 40][:32]
params = [p for p in model.parameters() if p.requires_grad]


def gnorm(term):
    model.zero_grad(set_to_none=True)
    g = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((x**2).sum() for x in g if x is not None)))


GE, GF, GS, RE, RF, RS = [], [], [], [], [], []
for b in DataLoader(picks, batch_size=2):
    b = b.to("cuda:0")
    out = model.predict(b)
    te = e_loss(out["energy"], b.energy, b.batch).mean()
    tf = f_loss(out["forces"], b.forces, b.batch,
                forces_variance=out["forces_variance"]).mean()
    ts = s_loss(out["stress"], b.stress.view(out["stress"].shape), b.batch).mean()
    RE.append(float(te)); RF.append(float(tf)); RS.append(float(ts))
    GE.append(gnorm(te)); GF.append(gnorm(tf)); GS.append(gnorm(ts))

ge, gf, gs = np.mean(GE), np.mean(GF), np.mean(GS)
print(f"measured on {len(picks)} MPTrj frames (natoms <= 40)\n")
print("unit-coefficient gradient norm per loss term:")
print(f"  energy  L1PerAtomLoss   raw {np.mean(RE):+.4e}   ||grad|| {ge:.4e}")
print(f"  force   NLLLossMVE      raw {np.mean(RF):+.4e}   ||grad|| {gf:.4e}")
print(f"  stress  L1AtomwiseLoss  raw {np.mean(RS):+.4e}   ||grad|| {gs:.4e}")

ce = tr["energy_loss_coef"]
cf = tr["force_loss_coef"]
cs = tr["stress_loss_coef"]
print(f"\nat the configured coefficients (e {ce}, f {cf}, s {cs}):")
print(f"  energy {ce*ge:.4e}   force {cf*gf:.4e}   stress {cs*gs:.4e}")
print(f"  force/energy gradient ratio = {(cf*gf)/(ce*ge):.2f}   (parity = 1.00)")

print(f"\nfor a force/energy gradient ratio of 1.00 at energy_loss_coef={ce}:")
print(f"  force_loss_coef = {ce*ge/gf:.3f}")
print(f"\nupstream's energy:stress ratio is 20:5, i.e. stress at 1/4 the energy")
print(f"coefficient. Here that puts the stress gradient at "
      f"{(cs*gs)/(ce*ge):.3f} of the energy's.")

# The combined norm, which is what clip_value has to sit above: the three terms
# share a backward pass and their gradients partly cancel, so this is not the
# sum of the three above.
TOT = []
for b in DataLoader(picks, batch_size=2):
    b = b.to("cuda:0")
    out = model.predict(b)
    total = (ce * e_loss(out["energy"], b.energy, b.batch).mean()
             + cf * f_loss(out["forces"], b.forces, b.batch,
                           forces_variance=out["forces_variance"]).mean()
             + cs * s_loss(out["stress"], b.stress.view(out["stress"].shape), b.batch).mean())
    TOT.append(gnorm(total))
print(f"\ncombined ||grad|| at these coefficients: mean {np.mean(TOT):.1f}  "
      f"p90 {np.percentile(TOT, 90):.1f}  max {np.max(TOT):.1f}")
print(f"  configured clip_value = {tr['clip_value']}  -> binds on "
      f"{100*np.mean(np.array(TOT) > tr['clip_value']):.0f}% of these batches")
