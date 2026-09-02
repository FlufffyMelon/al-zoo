"""Does the oracle's stress agree with the MPTrj stress the model trains on?

The two have to be in the same units and the same sign convention, because the
AL loop mixes fresh oracle labels into a buffer alongside dataset ones. Nothing
downstream would notice a mismatch: the trainer would simply fit whatever it is
handed. This redoes a handful of MPTrj frames through vasp_worker.py and
compares component by component -- the same shape of check the energies got.
"""
import json, os, pickle, subprocess, sys, tempfile, time

sys.path.insert(0, "/home/workspace/golf_worker")
import numpy as np

WORKER = "/home/workspace/golf_worker/distributed_dft/vasp_worker.py"
THREADS = os.environ.get("TEST_NUM_THREADS", "16")
EV_A3_TO_GPA = 160.21766208

frames = json.load(open("/tmp/mptrj_stress_frames.json"))
rows = []
with tempfile.TemporaryDirectory() as tmpdir:
    for frame in frames:
        payload = {k: frame[k] for k in ("z", "pos", "cell", "pbc", "natoms")}
        task_path = os.path.join(tmpdir, f"task_{frame['idx']}.pkl")
        result_path = os.path.join(tmpdir, f"result_{frame['idx']}.pkl")
        with open(task_path, "wb") as f:
            pickle.dump((frame["idx"], 0, payload), f)
        open(result_path, "wb").close()

        start = time.time()
        proc = subprocess.run(
            [sys.executable, WORKER, "--task_path", task_path,
             "--result_path", result_path, "--num_threads", THREADS],
            capture_output=True, text=True, timeout=7200,
        )
        if proc.returncode != 0:
            print(f"{frame['formula']}: worker failed\n{proc.stdout[-1500:]}")
            continue
        with open(result_path, "rb") as f:
            _, _, energy, forces, stress = pickle.load(f)
        if energy is None or stress is None:
            print(f"{frame['formula']}: no energy/stress back (SCF?)")
            continue

        n = frame["natoms"][0]
        label_stress = np.asarray(frame["label_stress"])
        stress = np.asarray(stress)
        de_mev = (energy - frame["label_energy"]) / n * 1000
        df = np.abs(np.asarray(forces) - np.asarray(frame["label_forces"])).max()
        rows.append((frame["formula"], n, de_mev, df, label_stress, stress))
        print(
            f"{frame['formula']:8s} n={n}  dE={de_mev:+7.1f} meV/atom  "
            f"max|dF|={df:.3f} eV/A  "
            f"P_label={-np.trace(label_stress)/3*EV_A3_TO_GPA:+7.3f} GPa  "
            f"P_oracle={-np.trace(stress)/3*EV_A3_TO_GPA:+7.3f} GPa  "
            f"max|ds|={np.abs(stress-label_stress).max()*EV_A3_TO_GPA:6.3f} GPa "
            f"({time.time()-start:.0f}s)",
            flush=True,
        )

assert rows, "no frame produced a comparison"
label = np.concatenate([r[4].reshape(-1) for r in rows])
oracle = np.concatenate([r[5].reshape(-1) for r in rows])
r = float(np.corrcoef(label, oracle)[0, 1])
slope = float(np.polyfit(label, oracle, 1)[0])
max_dev_gpa = float(np.abs(oracle - label).max() * EV_A3_TO_GPA)
print(f"\n{len(rows)} frames, {label.size} stress components")
print(f"  correlation      r = {r:+.4f}   (a flipped convention gives ~-1)")
print(f"  slope            {slope:.4f}     (kBar left unconverted gives ~1600)")
print(f"  max |difference| {max_dev_gpa:.3f} GPa")
# What this can establish is the convention and the scale -- a flipped sign
# gives r ~ -1 and unconverted kBar gives a slope of ~1600. It deliberately does
# NOT demand tight agreement: the oracle recomputes each frame as an independent
# static run, while the label was printed inside an ISIF=3 relaxation, and the
# residual below is measured, not assumed away. check_stress_finite_difference.py
# is what pins the oracle's own number.
assert r > 0.5, f"oracle stress does not track the labels at all: r={r}"
assert 0.5 < slope < 2.0, f"scale mismatch: slope={slope}"
assert max_dev_gpa < 5.0, f"max deviation {max_dev_gpa} GPa"
print("\nSame quantity, same units, same sign. Residual per frame: "
      f"up to {max_dev_gpa:.2f} GPa ({max_dev_gpa/160.21766208:.4f} eV/A^3).")
