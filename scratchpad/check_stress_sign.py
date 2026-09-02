"""Does the model's dE/de stress agree in SIGN with the aselmdb labels?

The backbone + energy_block of the pretrained (direct) baseline are exactly the
ones a gradient-mode model uses, so loading it into a regress_stress=True
gradient model gives a physically meaningful dE/de even though the direct
force/stress heads are dropped. If the label convention matched ASE's, the two
correlate positively; a strong negative correlation would mean the dataset
stores VASP's opposite sign and the loss would be training the model backwards.
"""
import os, sys
sys.path.insert(0, os.path.expanduser("~/al-zoo"))
os.environ.setdefault("RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

import numpy as np, torch
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from torch_geometric.loader import DataLoader
from GOLF.data import AseLmdbDataset

REPO = os.path.expanduser("~/al-zoo")
CKPT = os.path.expanduser(
    "~/al-zoo/results/baseline_equiformer_v3_mve_mptrj_2026_08_07_14_12_25_42/"
    "full_cp_epoch_70_nnp"
)
DB = os.path.expanduser("~/equiformer_v3/mptrj/aselmdb_uncorrected_total_energy")

if not OmegaConf.has_resolver("to_int"):
    OmegaConf.register_new_resolver("to_int", lambda x: int(x))

with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.2"):
    cfg = compose(config_name="train_baseline_equiformer_v3_mve",
                  overrides=[f"db_path={DB}", f"eval_db_path={DB}"],
                  return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)

model_cfg["regress_stress"] = True
model_cfg["direct_prediction"] = False   # dE/de, no stress head parameters
target = model_cfg.pop("_target_")
from GOLF.models import EquiformerV3MVE
model = EquiformerV3MVE(**model_cfg)

sd = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = {k[len("nnp."):]: v for k, v in sd.items() if k.startswith("nnp.")}
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"loaded: {len(sd)} tensors; missing={len(missing)} unexpected={len(unexpected)}")
print(f"  unexpected (dropped direct heads): {sorted({k.split('.')[0] for k in unexpected})}")
print(f"  missing: {sorted({k.split('.')[0] for k in missing})}")

device = "cuda:0"
model = model.to(device).eval()

ds = AseLmdbDataset(DB, element_references=True)
rng = np.random.default_rng(1)
# Small cells only: this runs a full backward per structure.
picks = []
for i in rng.choice(len(ds), size=600, replace=False):
    d = ds[int(i)]
    if int(d.natoms) <= 12:
        picks.append(d)
    if len(picks) == 24:
        break
print(f"{len(picks)} structures, natoms {min(int(d.natoms) for d in picks)}"
      f"..{max(int(d.natoms) for d in picks)}")

pred, true = [], []
for d in DataLoader(picks, batch_size=1):
    d = d.to(device)
    out = model.predict(d)
    pred.append(out["stress"].detach().float().cpu().numpy().reshape(9))
    true.append(d.stress.cpu().numpy().reshape(9))
pred = np.array(pred); true = np.array(true)

corr = np.corrcoef(pred.reshape(-1), true.reshape(-1))[0, 1]
slope = float(np.linalg.lstsq(pred.reshape(-1, 1), true.reshape(-1), rcond=None)[0])
print(f"\npearson r (pred vs label) = {corr:+.4f}")
print(f"least-squares slope label = {slope:+.4f} * pred")
print(f"pred  rms = {np.sqrt((pred**2).mean()):.5f} eV/A^3")
print(f"label rms = {np.sqrt((true**2).mean()):.5f} eV/A^3")
print(f"MAE       = {np.abs(pred-true).mean():.5f} eV/A^3")
print("\nverdict:", "SAME sign convention" if corr > 0.5 else
      ("OPPOSITE sign convention" if corr < -0.5 else "INCONCLUSIVE"))
for p, t in list(zip(pred, true))[:4]:
    print("  diag pred", np.round(p[[0,4,8]], 4), " label", np.round(t[[0,4,8]], 4))
