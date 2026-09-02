"""Stress-label statistics for the MPTrj aselmdb, and a sanity check on the
dataset's new `stress` field."""
import os, sys
sys.path.insert(0, os.path.expanduser("~/al-zoo"))
os.environ.setdefault("RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

import numpy as np, torch
from GOLF.data import AseLmdbDataset

DB = os.path.expanduser("~/equiformer_v3/mptrj/aselmdb_uncorrected_total_energy")
ds = AseLmdbDataset(DB, element_references=True)
print("len:", len(ds), "load_stress:", ds.load_stress)

rng = np.random.default_rng(0)
idx = rng.choice(len(ds), size=400, replace=False)
S, E, N, F = [], [], [], []
for i in idx:
    d = ds[int(i)]
    assert d.stress.shape == (1, 9), d.stress.shape
    S.append(d.stress.numpy().reshape(9))
    E.append(float(d.energy))
    N.append(int(d.natoms))
    F.append(d.forces.numpy())
S = np.array(S); E = np.array(E); N = np.array(N)
F = np.concatenate(F, 0)

print(f"stress  [eV/A^3]  rms={np.sqrt((S**2).mean()):.5f}  "
      f"mean|.|={np.abs(S).mean():.5f}  max|.|={np.abs(S).max():.5f}")
print(f"        diagonal mean = {S[:, [0,4,8]].mean():+.5f} "
      f"(GPa: {S[:, [0,4,8]].mean()*160.21766:+.3f})")
print(f"        off-diag  rms = {np.sqrt((S[:, [1,2,3,5,6,7]]**2).mean()):.5f}")
print(f"        symmetric? max|S-S^T| = "
      f"{np.abs(S.reshape(-1,3,3) - S.reshape(-1,3,3).transpose(0,2,1)).max():.2e}")
print(f"energy  [eV]      rms={np.sqrt((E**2).mean()):.3f}  "
      f"per-atom rms={np.sqrt(((E/N)**2).mean()):.3f}")
print(f"forces  [eV/A]    rms={np.sqrt((F**2).mean()):.4f}")
print(f"natoms mean={N.mean():.1f}")

print("\nMSE scales (what each loss term sees at a random-init model):")
print(f"  energy MSE ~ {(E**2).mean():.3e}")
print(f"  stress MSE ~ {(S**2).mean():.3e}")
print(f"  ratio energy/stress = {(E**2).mean()/(S**2).mean():.3e}")
