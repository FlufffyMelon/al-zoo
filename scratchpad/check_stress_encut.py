"""Is the oracle-vs-label stress gap our basis set, or the label's?

A stress computed in a finite plane-wave basis carries a Pulay term. Both the
oracle and MP ran ENCUT 520 -- but MP's number came from inside an ISIF=3
relaxation, where VASP keeps the basis it built for the *starting* cell while
the cell moves, whereas a fresh static run builds the basis for the cell it is
given. If that is the gap, raising ENCUT moves the oracle's stress by about as
much as the gap itself, and it converges away from the label rather than
towards it.
"""
import json, os, pickle, subprocess, sys, tempfile

sys.path.insert(0, "/home/workspace/golf_worker")
import numpy as np

WORKER = "/home/workspace/golf_worker/distributed_dft/vasp_worker.py"
THREADS = os.environ.get("TEST_NUM_THREADS", "16")
GPA = 160.21766208
FORMULA = os.environ.get("FRAME", "CrP2Ti")

frame = next(f for f in json.load(open("/tmp/mptrj_stress_frames.json"))
             if f["formula"] == FORMULA)
payload = {k: frame[k] for k in ("z", "pos", "cell", "pbc", "natoms")}
label = np.asarray(frame["label_stress"])
print(f"{FORMULA}: label P = {-np.trace(label)/3*GPA:+.3f} GPa")

with tempfile.TemporaryDirectory() as tmpdir:
    for encut in (520, 700, 900):
        task_path = os.path.join(tmpdir, f"t{encut}.pkl")
        result_path = os.path.join(tmpdir, f"r{encut}.pkl")
        with open(task_path, "wb") as f:
            pickle.dump((0, 0, payload), f)
        open(result_path, "wb").close()
        proc = subprocess.run(
            [sys.executable, WORKER, "--task_path", task_path,
             "--result_path", result_path, "--num_threads", THREADS],
            capture_output=True, text=True, timeout=7200,
            env=dict(os.environ, VASP_ENCUT=str(encut)),
        )
        assert proc.returncode == 0, proc.stdout[-1500:]
        with open(result_path, "rb") as f:
            _, _, energy, _, stress = pickle.load(f)
        stress = np.asarray(stress)
        print(
            f"  ENCUT {encut}: P = {-np.trace(stress)/3*GPA:+7.3f} GPa   "
            f"max|s - label| = {np.abs(stress-label).max()*GPA:6.3f} GPa   "
            f"E = {energy:.4f} eV",
            flush=True,
        )
