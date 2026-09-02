"""Is the returned stress really dE/de for this level of theory?

Independent of MPTrj and of ASE's parsing: strain the Si cell by +-0.5%, take
the energies the same worker returns, and compare -dE/dV against the pressure
read out of the stress tensor. Agreement means the number is the derivative of
the energy the oracle itself reports -- sign, magnitude and units together.
"""
import os, pickle, subprocess, sys, tempfile

sys.path.insert(0, "/home/workspace/golf_worker")
import numpy as np
from ase import Atoms
from distributed_dft.vasp_worker import mp_kpoint_mesh

sys.path.insert(0, "/home/workspace/golf_worker/scripts")
from test_vasp_worker import si_payload, LATTICE  # noqa: E402

WORKER = "/home/workspace/golf_worker/distributed_dft/vasp_worker.py"
THREADS = os.environ.get("TEST_NUM_THREADS", "16")
GPA = 160.21766208
EPS = 0.005


def scaled_payload(scale):
    p = si_payload()
    p["cell"] = [(np.asarray(p["cell"]).reshape(3, 3) * scale).tolist()]
    p["pos"] = (np.asarray(p["pos"]) * scale).tolist()
    return p


def run(payload, tag, tmpdir):
    task_path = os.path.join(tmpdir, f"t{tag}.pkl")
    result_path = os.path.join(tmpdir, f"r{tag}.pkl")
    with open(task_path, "wb") as f:
        pickle.dump((0, 0, payload), f)
    open(result_path, "wb").close()
    proc = subprocess.run(
        [sys.executable, WORKER, "--task_path", task_path,
         "--result_path", result_path, "--num_threads", THREADS],
        capture_output=True, text=True, timeout=7200,
    )
    assert proc.returncode == 0, proc.stdout[-1500:]
    with open(result_path, "rb") as f:
        return pickle.load(f)


meshes = []
for scale in (1 - EPS, 1.0, 1 + EPS):
    cell = np.asarray(scaled_payload(scale)["cell"]).reshape(3, 3)
    meshes.append(mp_kpoint_mesh(Atoms(numbers=[14, 14], positions=[[0, 0, 0]] * 2,
                                       cell=cell, pbc=True)))
assert len({tuple(m[0]) for m in meshes}) == 1, f"k-mesh changes with strain: {meshes}"
print(f"same k-mesh at all three volumes: {meshes[0][0]}")

with tempfile.TemporaryDirectory() as tmpdir:
    energies, volumes = [], []
    for i, scale in enumerate((1 - EPS, 1.0, 1 + EPS)):
        payload = scaled_payload(scale)
        _, _, energy, _, stress = run(payload, i, tmpdir)
        cell = np.asarray(payload["cell"]).reshape(3, 3)
        volumes.append(abs(np.linalg.det(cell)))
        energies.append(energy)
        if scale == 1.0:
            reported = -np.trace(np.asarray(stress)) / 3
        print(f"  scale {scale:.3f}: V = {volumes[-1]:.4f} A^3, E = {energy:.6f} eV",
              flush=True)

# Central difference: P = -dE/dV.
p_fd = -(energies[2] - energies[0]) / (volumes[2] - volumes[0])
print(f"\n  P from -dE/dV      = {p_fd*GPA:+.4f} GPa")
print(f"  P from the stress  = {reported*GPA:+.4f} GPa")
diff = abs(p_fd - reported) * GPA
print(f"  difference         = {diff:.4f} GPa")
assert diff < 0.15, f"stress is not the derivative of the energy: {diff:.3f} GPa apart"
print("\nThe returned stress is dE/de of the energy the oracle reports.")
