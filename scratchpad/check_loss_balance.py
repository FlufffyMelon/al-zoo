"""What each loss term is worth at the start of the stress pretraining run.

Builds exactly what train_baseline_equiformer_v3_mve_stress.yaml builds, warm
-started from the existing stress-free baseline (the realistic workflow: the
backbone is trained, the stress_block is not), and reports the three loss terms
on real MPTrj batches so the stress coefficient can be picked rather than
guessed.
"""
import os, sys
sys.path.insert(0, os.path.expanduser("~/al-zoo"))
os.environ.setdefault("RANK","0"); os.environ.setdefault("WORLD_SIZE","1"); os.environ.setdefault("LOCAL_RANK","0")

import numpy as np, torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from torch.nn.functional import mse_loss
from torch_geometric.loader import DataLoader
from GOLF.data import AseLmdbDataset
from GOLF.models import EquiformerV3MVE
from GOLF.models.losses import NLLLossMVE

REPO = os.path.expanduser("~/al-zoo")
DB = os.path.expanduser("~/equiformer_v3/mptrj/aselmdb_uncorrected_total_energy")
CKPT = os.path.expanduser(
    "~/al-zoo/results/baseline_equiformer_v3_mve_mptrj_2026_08_07_14_12_25_42/"
    "full_cp_epoch_70_nnp")

if not OmegaConf.has_resolver("to_int"):
    OmegaConf.register_new_resolver("to_int", lambda x: int(x))
with initialize_config_dir(config_dir=os.path.join(REPO,"configs"), version_base="1.2"):
    cfg = compose(config_name="train_baseline_equiformer_v3_mve_stress",
                  overrides=[f"db_path={DB}", f"eval_db_path={DB}"],
                  return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    mc = OmegaConf.to_container(cfg.model, resolve=True)
    coef_e = cfg.trainer.energy_loss_coef
    coef_f = cfg.trainer.force_loss_coef
    coef_s = cfg.trainer.stress_loss_coef
mc.pop("_target_")
model = EquiformerV3MVE(**mc)

sd = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = {k[len("nnp."):]: v for k, v in sd.items() if k.startswith("nnp.")}
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"warm start: missing={sorted({k.split('.')[0] for k in missing})} "
      f"unexpected={sorted({k.split('.')[0] for k in unexpected})}")

model = model.to("cuda:0").eval()
ds = AseLmdbDataset(DB, element_references=True)
rng = np.random.default_rng(3)
picks = [ds[int(i)] for i in rng.choice(len(ds), size=64, replace=False)]
picks = [d for d in picks if int(d.natoms) <= 40][:32]
nll = NLLLossMVE()

E, F, S = [], [], []
with torch.no_grad():
    for b in DataLoader(picks, batch_size=2):
        b = b.to("cuda:0")
        out = model.predict(b)
        E.append(float(mse_loss(out["energy"], b.energy)))
        F.append(float(nll(out["forces"], b.forces, b.batch,
                           forces_variance=out["forces_variance"]).mean()))
        S.append(float(mse_loss(out["stress"], b.stress.view(out["stress"].shape))))
E, F, S = np.mean(E), np.mean(F), np.mean(S)
print(f"\nraw losses on {len(picks)} MPTrj frames (natoms <= 40):")
print(f"  energy MSE   = {E:.4e}   (x{coef_e})  -> {coef_e*E:.4e}")
print(f"  force  NLL   = {F:.4e}   (x{coef_f})  -> {coef_f*F:.4e}")
print(f"  stress MSE   = {S:.4e}   (x{coef_s:.0e})  -> {coef_s*S:.4e}")
tot = coef_e*E + coef_f*F + coef_s*S
print(f"\nshare of total loss at the configured coefficients:")
print(f"  energy {100*coef_e*E/tot:5.1f}%   force {100*coef_f*F/tot:5.1f}%   "
      f"stress {100*coef_s*S/tot:5.1f}%")
print("\nstress share at other coefficients:")
for c in (1e3, 1e4, 3e4, 1e5, 3e5, 1e6):
    t = coef_e*E + coef_f*F + c*S
    print(f"  {c:8.0e} -> {100*c*S/t:5.1f}%   (term {c*S:.3e})")
print("\nfor reference, the stress term once the head is converged")
print("  (a good MLIP reaches ~1e-3 eV/A^3 MAE -> MSE ~1e-6):")
for c in (1e4, 1e5, 1e6):
    print(f"  {c:8.0e} -> term {c*1e-6:.3e}  vs energy term {coef_e*E:.3e}")
