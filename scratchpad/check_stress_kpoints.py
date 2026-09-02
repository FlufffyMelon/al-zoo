"""How much of the oracle-vs-label stress gap is the k-mesh?

Stress converges far more slowly with k-points than energy does. MP built its
mesh from the cell the *trajectory* started in and kept it as the cell moved,
so a mid-trajectory frame's label carries a mesh that a fresh static run would
not choose. If that is the gap, the oracle's stress moves by about the size of
the gap between the MP density (64) and a converged one.
"""
import json, os, pickle, subprocess, sys, tempfile

sys.path.insert(0, "/home/workspace/golf_worker")
import numpy as np
from ase import Atoms
from distributed_dft.vasp_worker import mp_kpoint_mesh

WORKER = "/home/workspace/golf_worker/distributed_dft/vasp_worker.py"
THREADS = os.environ.get("TEST_NUM_THREADS", "16")
GPA = 160.21766208
FORMULA = os.environ.get("FRAME", "CrP2Ti")

frame = next(f for f in json.load(open("/tmp/mptrj_stress_frames.json"))
             if f["formula"] == FORMULA)
payload = {k: frame[k] for k in ("z", "pos", "cell", "pbc", "natoms")}
label = np.asarray(frame["label_stress"])
atoms = Atoms(numbers=frame["z"], positions=frame["pos"],
              cell=np.asarray(frame["cell"]).reshape(3, 3), pbc=True)
print(f"{FORMULA}: label P = {-np.trace(label)/3*GPA:+.3f} GPa")

with tempfile.TemporaryDirectory() as tmpdir:
    for density in (64, 200, 500):
        mesh, gamma = mp_kpoint_mesh(atoms, density)
        task_path = os.path.join(tmpdir, f"t{density}.pkl")
        result_path = os.path.join(tmpdir, f"r{density}.pkl")
        with open(task_path, "wb") as f:
            pickle.dump((0, 0, payload), f)
        open(result_path, "wb").close()
        proc = subprocess.run(
            [sys.executable, WORKER, "--task_path", task_path,
             "--result_path", result_path, "--num_threads", THREADS],
            capture_output=True, text=True, timeout=7200,
            env=dict(os.environ, VASP_RECIPROCAL_DENSITY=str(density)),
        )
        assert proc.returncode == 0, proc.stdout[-1500:]
        with open(result_path, "rb") as f:
            _, _, energy, _, stress = pickle.load(f)
        stress = np.asarray(stress)
        print(
            f"  density {density:3d} (mesh {mesh}): P = {-np.trace(stress)/3*GPA:+7.3f} GPa   "
            f"max|s - label| = {np.abs(stress-label).max()*GPA:6.3f} GPa   "
            f"E/atom = {energy/len(atoms):.5f} eV",
            flush=True,
        )
