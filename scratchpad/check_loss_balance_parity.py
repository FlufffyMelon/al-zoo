"""What each loss term is worth under the parity balance, against the old one.

`stress_loss_coef: 1e4` in the config this replaces was measured rather than
chosen (scratchpad/check_loss_balance.py). The parity config changes the loss
*functions* as well as the coefficients -- a coefficient means nothing without
the form it multiplies -- so the balance has to be re-measured, not inherited.

Builds exactly what train_baseline_equiformer_v3_mve_stress_parity.yaml builds,
warm-started from the epoch-70 stress checkpoint (the realistic workflow: the
trunk and the stress head are both already trained), and reports every term on
real MPTrj batches under both configs side by side.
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
CKPT = os.environ.get(
    "CKPT",
    os.path.expanduser(
        "~/al-zoo/results/baseline_equiformer_v3_mve_stress_mptrj_2026_09_03_10_09_28_42/"
        "full_cp_epoch_70_nnp"
    ),
)
CONFIGS = [
    "train_baseline_equiformer_v3_mve_stress",
    "train_baseline_equiformer_v3_mve_stress_parity",
]

if not OmegaConf.has_resolver("to_int"):
    OmegaConf.register_new_resolver("to_int", lambda x: int(x))


def load_cfg(name):
    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.2"):
        cfg = compose(
            config_name=name,
            overrides=[f"db_path={DB}", f"eval_db_path={DB}"],
            return_hydra_config=True,
        )
        HydraConfig.instance().set_config(cfg)
        # Resolve only the subtrees in use. Resolving the whole config walks
        # hydra.sweep.subdir, which interpolates hydra.job.num -- unset outside
        # a real hydra job, and a MissingMandatoryValue here rather than a
        # meaningful error.
        return {
            "model": OmegaConf.to_container(cfg.model, resolve=True),
            "trainer": OmegaConf.to_container(cfg.trainer, resolve=True),
        }, cfg


plain, raw = load_cfg(CONFIGS[0])
mc = dict(plain["model"])
mc.pop("_target_")
model = EquiformerV3MVE(**mc)

sd = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = {k[len("nnp."):]: v for k, v in sd.items() if k.startswith("nnp.")}
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"warm start from {os.path.basename(CKPT)}: "
      f"missing={sorted({k.split('.')[0] for k in missing})} "
      f"unexpected={sorted({k.split('.')[0] for k in unexpected})}")
model = model.to("cuda:0").eval()

ds = AseLmdbDataset(DB, element_references=True)
rng = np.random.default_rng(3)
picks = [ds[int(i)] for i in rng.choice(len(ds), size=256, replace=False)]
picks = [d for d in picks if int(d.natoms) <= 40][:128]
print(f"measuring on {len(picks)} MPTrj frames (natoms <= 40)\n")

# Cache one forward pass per batch and score it under both loss sets, so the two
# configs are compared on identical predictions rather than on separate samples.
outs = []
with torch.no_grad():
    for b in DataLoader(picks, batch_size=2):
        b = b.to("cuda:0")
        outs.append((b, model.predict(b)))

for name in CONFIGS:
    cfg, _ = load_cfg(name)
    tr = cfg["trainer"]
    e_loss = instantiate(OmegaConf.create(tr["energy_loss"]))
    f_loss = instantiate(OmegaConf.create(tr["force_loss"]))
    s_loss = instantiate(OmegaConf.create(tr["stress_loss"]))
    ce, cf, cs = tr["energy_loss_coef"], tr["force_loss_coef"], tr["stress_loss_coef"]

    E, F, S = [], [], []
    with torch.no_grad():
        for b, out in outs:
            E.append(float(e_loss.loss(out["energy"], b.energy, b.batch).mean()))
            F.append(float(f_loss.loss(out["forces"], b.forces, b.batch,
                                       forces_variance=out["forces_variance"]).mean()))
            S.append(float(s_loss.loss(out["stress"],
                                       b.stress.view(out["stress"].shape), b.batch).mean()))
    E, F, S = np.mean(E), np.mean(F), np.mean(S)
    te, tf, ts = ce * E, cf * F, cs * S
    tot = te + tf + ts
    print(f"=== {name} ===")
    print(f"  energy {type(e_loss.loss).__name__:16s} raw {E:.4e}  x{ce:<9g} -> {te:.4e}  ({100*te/tot:5.1f}%)")
    print(f"  force  {type(f_loss.loss).__name__:16s} raw {F:.4e}  x{cf:<9g} -> {tf:.4e}  ({100*tf/tot:5.1f}%)")
    print(f"  stress {type(s_loss.loss).__name__:16s} raw {S:.4e}  x{cs:<9g} -> {ts:.4e}  ({100*ts/tot:5.1f}%)")
    print(f"  force:energy term ratio = {tf/te:.3f}   (upstream trains at 1.000)\n")

print("what coefficient 5 would have meant on the OLD stress loss (MSE):")
cfg_old, _ = load_cfg(CONFIGS[0])
s_mse = instantiate(OmegaConf.create(cfg_old["trainer"]["stress_loss"]))
with torch.no_grad():
    smse = np.mean([float(s_mse.loss(o["stress"], b.stress.view(o["stress"].shape), b.batch).mean())
                    for b, o in outs])
print(f"  stress MSE raw {smse:.4e} x5 -> {5*smse:.4e}  -- the head would not train.")
