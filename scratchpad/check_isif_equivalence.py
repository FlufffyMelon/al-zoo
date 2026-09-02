"""Does asking VASP for the stress change the energy or the forces?

The claim in vasp_worker.py -- and the reason ISIF could be raised under a
running AL loop without invalidating anything already in the replay buffer -- is
that ISIF only selects what gets *computed*, not what gets computed *from*.
IBRION=-1 and NSW=0 keep the run static either way. This runs the same cell
twice on the same machine, once with VASP_STRESS=0 (ISIF=0) and once with it on
(ISIF=2), and compares.
"""
import os, pickle, subprocess, sys, tempfile

sys.path.insert(0, "/home/workspace/golf_worker")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.test_vasp_worker import si_payload, WORKER  # noqa: E402

THREADS = os.environ.get("TEST_NUM_THREADS", "16")


def run(tag, tmpdir, stress_on):
    task_path = os.path.join(tmpdir, f"task_{tag}.pkl")
    result_path = os.path.join(tmpdir, f"result_{tag}.pkl")
    with open(task_path, "wb") as f:
        pickle.dump((1, 0, si_payload(displace=0.1)), f)
    open(result_path, "wb").close()
    env = dict(os.environ, VASP_STRESS="1" if stress_on else "0")
    proc = subprocess.run(
        [sys.executable, WORKER, "--task_path", task_path,
         "--result_path", result_path, "--num_threads", THREADS],
        capture_output=True, text=True, timeout=3600, env=env,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    with open(result_path, "rb") as f:
        return pickle.load(f)


with tempfile.TemporaryDirectory() as tmpdir:
    off = run("isif0", tmpdir, stress_on=False)
    on = run("isif2", tmpdir, stress_on=True)

assert len(off) == 5 and len(on) == 5, (len(off), len(on))
print(f"ISIF=0: {len(off)}-tuple, stress={off[4]}")
assert off[4] is None, "VASP_STRESS=0 should return no stress"
print("PASS  VASP_STRESS=0 still returns a 5-tuple, with stress None")

de = abs(on[2] - off[2])
df = np.abs(np.asarray(on[3]) - np.asarray(off[3])).max()
print(f"E(ISIF=0) = {off[2]:.9f} eV   E(ISIF=2) = {on[2]:.9f} eV   dE = {de:.2e} eV")
print(f"max |dF|  = {df:.2e} eV/A   (max |F| = {np.abs(np.asarray(on[3])).max():.4f})")
assert de < 1e-6, f"ISIF changed the energy by {de:.3e} eV"
assert df < 1e-6, f"ISIF changed the forces by {df:.3e} eV/A"
print("PASS  ISIF=2 leaves energy and forces untouched")

stress = np.asarray(on[4])
print(f"stress (eV/A^3):\n{stress}")
print(f"P = {-np.trace(stress) / 3 * 160.21766208:.3f} GPa")
print("\nAll checks passed.")
