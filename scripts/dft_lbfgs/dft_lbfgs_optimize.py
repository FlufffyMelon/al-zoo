"""DFT-driven L-BFGS relaxation of the test set on the distributed DFT worker pool.

``test_trajectories.lmdb`` was relaxed with a different optimizer than the L-BFGS
the NNP evaluation uses. This script re-relaxes the starting conformations of
``test_trajectories_initial.lmdb`` with the SAME L-BFGS (``GOLF.optim.LBFGS``:
lr=1, no line search, history 100), but with wB97X-D/def2-SVP energies/forces
from the Redis worker pool as the oracle (Hartree, Hartree/Angstrom, as in the
NNP training data).

One L-BFGS iteration = one DFT gradient. The NNP evaluation calls
``LBFGS.step`` with ``max_iter=5`` once per env step, so its 200 env steps are
~1000 iterations here. Because the optimizer state persists across those calls,
the chunked NNP run and the uninterrupted loop below visit the same iterates
(checked by ``test_lbfgs_equivalence.py``).

Each conformation is sequential (the next geometry needs the previous
gradient), so the driver keeps as many conformations in flight as there are live
workers (``worker:hb:*`` heartbeats), each with exactly one pending DFT task.

Everything is persisted. ``<out-dir>/traj/conf_NNNNN.jsonl`` is an append-only,
fsync'ed event log per conformation and the ONLY source of truth:
  init   -- molecule, starting geometry, reference data, L-BFGS settings
  submit -- task id + geometry, written BEFORE the task is pushed to Redis
  eval   -- DFT energy + forces for a geometry (every successful gradient)
  fail   -- a failed / lost DFT attempt (geometry is retried)
  done   -- terminal status (converged / max_iter / stalled / diverged / dft_failed)
  reopen -- a finished conformation continued: max_iter with a larger --max-iter, or
            a status listed in --reopen-statuses (e.g. diverged with a looser guard)
Resuming (just rerun the same command) replays every log through L-BFGS, checks
the replayed geometries against the logged ones, and continues; a pending task
is collected from Redis if its result is there, waited for if it is still queued
or being computed, and resubmitted if it was lost.

Usage (on the GPU server, where Redis runs):
  PY=python
  $PY scripts/dft_lbfgs/dft_lbfgs_optimize.py run --out-dir results/dft_lbfgs/<name> \
      --max-iter 200 [--n-confs 96] [--fmax-tol 1e-5]
  $PY scripts/dft_lbfgs/dft_lbfgs_optimize.py summary --out-dir results/dft_lbfgs/<name>
  # export: golf_env's py-lmdb 2.1.0 on the head node corrupts every write, use conda base
  python scripts/dft_lbfgs/dft_lbfgs_optimize.py export \
      --out-dir results/dft_lbfgs/<name> --lmdb results/dft_lbfgs/<name>/dft_lbfgs_trajectories.lmdb
"""

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import pickle
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from datetime import datetime
from typing import Dict, List, Optional

import lmdb
import numpy as np
import orjson

try:
    import redis
except ImportError:  # summary/export do not need it
    redis = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DB = os.path.join(REPO_ROOT, "data", "test_trajectories_initial.lmdb")
HARTREE2KCAL = 627.509474

logger = logging.getLogger("dft_lbfgs")


# ── L-BFGS ───────────────────────────────────────────────────────────────


def _dot(a: np.ndarray, b: np.ndarray) -> float:
    # Exactly rounded, so replaying a log reproduces the iterates bit-for-bit
    # regardless of BLAS build / thread count.
    return math.fsum(a * b)


class LBFGS:
    """Uninterrupted re-implementation of ``GOLF.optim.LBFGS`` without line search.

    ``step(x, loss, grad)`` takes the energy and gradient at the current iterate
    ``x`` (flat) and returns ``(x_next, None)``, or ``(x, reason)`` when the torch
    optimizer would never move again ("grad_tol": max|g| <= tolerance_grad;
    "no_descent": the direction is not a descent direction).
    """

    def __init__(self, lr=1.0, history_size=100, tolerance_grad=1e-7, tolerance_change=1e-9):
        self.lr = lr
        self.history_size = history_size
        self.tolerance_grad = tolerance_grad
        self.tolerance_change = tolerance_change
        self.n_iter = 0
        self.d = None
        self.t = None
        self.old_dirs: List[np.ndarray] = []
        self.old_stps: List[np.ndarray] = []
        self.ro: List[float] = []
        self.H_diag = 1.0
        self.prev_flat_grad = None

    def step(self, x: np.ndarray, loss: float, flat_grad: np.ndarray):
        if np.abs(flat_grad).max() <= self.tolerance_grad:
            return x, "grad_tol"

        self.n_iter += 1
        if self.n_iter == 1:
            d = -flat_grad
            self.old_dirs, self.old_stps, self.ro = [], [], []
            self.H_diag = 1.0
        else:
            y = flat_grad - self.prev_flat_grad
            s = self.d * self.t
            ys = _dot(y, s)
            if ys > 1e-10:
                if len(self.old_dirs) == self.history_size:
                    self.old_dirs.pop(0)
                    self.old_stps.pop(0)
                    self.ro.pop(0)
                self.old_dirs.append(y)
                self.old_stps.append(s)
                self.ro.append(1.0 / ys)
                self.H_diag = ys / _dot(y, y)

            num_old = len(self.old_dirs)
            al = [0.0] * num_old
            q = -flat_grad
            for i in range(num_old - 1, -1, -1):
                al[i] = _dot(self.old_stps[i], q) * self.ro[i]
                q = q - al[i] * self.old_dirs[i]
            r = q * self.H_diag
            for i in range(num_old):
                be_i = _dot(self.old_dirs[i], r) * self.ro[i]
                r = r + (al[i] - be_i) * self.old_stps[i]
            d = r

        self.prev_flat_grad = flat_grad.copy()
        if self.n_iter == 1:
            t = min(1.0, 1.0 / np.abs(flat_grad).sum()) * self.lr
        else:
            t = self.lr
        self.d, self.t = d, t

        if _dot(flat_grad, d) > -self.tolerance_change:
            return x, "no_descent"
        return x + t * d, None


# ── Persistence ──────────────────────────────────────────────────────────


def append_event(path: str, event: dict) -> None:
    event = {"time": time.time(), **event}
    line = json.dumps(event, separators=(",", ":")) + "\n"
    with open(path, "a") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read_events(path: str) -> List[dict]:
    events = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.endswith("\n"):
                # Torn final line from a crash mid-write: everything before it
                # was fsync'ed, so dropping it loses at most that one event.
                logger.warning(f"{path}:{lineno}: dropping incomplete trailing line")
                break
            events.append(json.loads(line))
    return events


def conf_log_path(out_dir: str, key: int) -> str:
    return os.path.join(out_dir, "traj", f"conf_{key:05d}.jsonl")


def load_atomrefs(db_path: str) -> np.ndarray:
    """Per-element reference energies (Ha, indexed by Z). The lmdb energies are
    DFT total energies minus the sum of these over the molecule's atoms."""
    env = lmdb.open(db_path, subdir=False, readonly=True, lock=False, readahead=False, meminit=False)
    with env.begin() as txn:
        blob = txn.get(b"atomrefs")
        try:
            raw = orjson.loads(zlib.decompress(blob))
        except zlib.error:
            raw = orjson.loads(blob)
    env.close()
    return np.asarray(raw["energy"] if isinstance(raw, dict) else raw, dtype=np.float64)


def load_initial_db(db_path: str) -> Dict[int, dict]:
    env = lmdb.open(db_path, subdir=False, readonly=True, lock=False, readahead=False, meminit=False)
    confs = {}
    with env.begin() as txn:
        for k, v in txn.cursor():
            if not k.isdigit():
                continue
            confs[int(k)] = orjson.loads(zlib.decompress(v))
    env.close()
    return confs


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(
            ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        ).stdout.strip() or None
    except Exception:
        return None


# ── Per-conformation state ───────────────────────────────────────────────


class Conformation:
    """Replayable state of one relaxation, rebuilt from its event log."""

    def __init__(self, key: int, path: str, lbfgs_params: dict):
        self.key = key
        self.path = path
        self.lbfgs = LBFGS(**lbfgs_params)
        self.numbers: List[int] = []
        self.x: Optional[np.ndarray] = None  # geometry awaiting / last given a gradient
        self.iteration = 0  # index of the geometry in self.x
        self.e0: Optional[float] = None
        self.last_eval: Optional[dict] = None
        self.status = "new"  # new | active | <terminal status>
        self.pending: Optional[dict] = None  # {"task_id", "iter", "submitted", "attempt", "lost"}
        self.attempts = 0  # failed attempts on the current geometry
        self.lost = 0
        self.stop_reason: Optional[str] = None

    # Replay ------------------------------------------------------------

    def replay(self, events: List[dict]) -> None:
        init = events[0]
        assert init["event"] == "init", f"{self.path}: first event is not init"
        self.numbers = init["numbers"]
        self.x = np.asarray(init["positions"], dtype=np.float64).ravel()
        self.iteration = 0
        self.status = "active"
        for ev in events[1:]:
            kind = ev["event"]
            if kind == "submit":
                self._check_geometry(ev)
                self.pending = {
                    "task_id": ev["task_id"],
                    "iter": ev["iter"],
                    "submitted": ev["time"],
                    "attempt": ev.get("attempt", 0),
                }
            elif kind == "fail":
                self.pending = None
                self.attempts = ev["attempt"] + 1 if ev["reason"] != "lost" else self.attempts
                self.lost += ev["reason"] == "lost"
            elif kind == "eval":
                self._check_geometry(ev)
                self.pending = None
                self._apply_eval(ev)
            elif kind == "done":
                self.status = ev["status"]
                self.pending = None
            elif kind == "reopen":
                self.status = "active"
                self.attempts = 0
                self.lost = 0

    def _check_geometry(self, ev: dict) -> None:
        assert ev["iter"] == self.iteration, (
            f"{self.path}: event for iter {ev['iter']} but replay is at {self.iteration}"
        )
        logged = np.asarray(ev["positions"], dtype=np.float64).ravel()
        if not np.array_equal(logged, self.x):
            diff = np.abs(logged - self.x).max()
            raise RuntimeError(
                f"{self.path}: replayed geometry for iter {self.iteration} differs from the "
                f"logged one by {diff:.3e} A -- L-BFGS settings or code changed?"
            )

    def _apply_eval(self, ev: dict) -> None:
        """Feed one DFT gradient to L-BFGS and advance to the next geometry."""
        self.last_eval = ev
        self.attempts = 0
        if self.e0 is None:
            self.e0 = ev["energy"]
        forces = np.asarray(ev["forces"], dtype=np.float64).ravel()
        x_next, reason = self.lbfgs.step(self.x, ev["energy"], -forces)
        self.stop_reason = reason
        if reason is None:
            self.x = x_next
            self.iteration += 1

    # Decisions ---------------------------------------------------------

    def terminal_status(self, args) -> Optional[str]:
        """Status to finish with after the latest eval, or None to continue."""
        ev = self.last_eval
        if ev is None:
            return None
        if ev["fmax"] <= args.fmax_tol:
            return "converged"
        if self.stop_reason is not None:
            return "stalled"  # the NNP-side optimizer would never move again either
        if ev["energy"] - self.e0 > args.max_energy_rise:
            return "diverged"
        if ev["iter"] >= args.max_iter:
            return "max_iter"
        return None


# ── Driver ───────────────────────────────────────────────────────────────


class Driver:
    def __init__(self, args):
        self.args = args
        self.out_dir = os.path.abspath(args.out_dir)
        self.r = redis.Redis(host=args.redis_host, port=args.redis_port, protocol=2)
        self.lbfgs_params = dict(
            lr=args.lr,
            history_size=args.history_size,
            tolerance_grad=args.tolerance_grad,
            tolerance_change=args.tolerance_change,
        )
        self.confs: Dict[int, Conformation] = {}
        self.queue: List[int] = []  # not-yet-started conformation keys, in order
        self.n_live_workers = 0
        self.eval_times: List[float] = []  # completion times, for the rate estimate
        self.dft_seconds: List[float] = []
        self.stop_requested = False
        self.started = time.time()

    # Setup -------------------------------------------------------------

    def setup(self) -> None:
        a = self.args
        os.makedirs(os.path.join(self.out_dir, "traj"), exist_ok=True)

        self._lock = open(os.path.join(self.out_dir, "driver.lock"), "a+")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.seek(0)
            logger.error(f"Another driver ({self._lock.read().strip()}) holds "
                         f"{self.out_dir}/driver.lock -- refusing to run twice.")
            sys.exit(1)
        self._lock.truncate(0)
        self._lock.write(f"{socket.gethostname()} {os.getpid()}\n")
        self._lock.flush()

        # The L-BFGS settings and the input set are fixed for the life of a run
        # directory; stopping criteria (max_iter, fmax_tol, ...) may change.
        meta_path = os.path.join(self.out_dir, "run_meta.json")
        meta = {"db_path": os.path.abspath(a.db_path), "lbfgs": self.lbfgs_params,
                "functional": "wb97x-d/def2-svp (worker.py)", "units": "Hartree, Hartree/Angstrom, Angstrom"}
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                old = json.load(f)
            for k in ("db_path", "lbfgs"):
                if old[k] != meta[k]:
                    sys.exit(f"run_meta.json has {k}={old[k]!r}, this invocation {meta[k]!r}; use a new --out-dir.")
        else:
            meta["created"] = datetime.now().isoformat()
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

        with open(os.path.join(self.out_dir, "invocations.jsonl"), "a") as f:
            f.write(json.dumps({
                "time": datetime.now().isoformat(), "host": socket.gethostname(), "pid": os.getpid(),
                "argv": sys.argv, "args": vars(a), "git_commit": git_commit(),
                "script_sha256": file_sha256(os.path.abspath(__file__)),
            }) + "\n")

        logger.info(f"Loading {a.db_path}")
        self.db = load_initial_db(a.db_path)
        self.atomrefs = load_atomrefs(a.db_path)
        keys = sorted(self.db)
        if a.conf_ids:
            wanted = parse_ids(a.conf_ids)
            keys = [k for k in keys if k in wanted]
        if a.n_confs is not None:
            keys = keys[: a.n_confs]
        logger.info(f"{len(keys)} conformations selected ({keys[0]}..{keys[-1]})")

        n_resumed = 0
        for key in keys:
            path = conf_log_path(self.out_dir, key)
            if not os.path.exists(path):
                self.queue.append(key)
                continue
            conf = Conformation(key, path, self.lbfgs_params)
            conf.replay(read_events(path))
            self.confs[key] = conf
            n_resumed += 1
            # Replay already advanced L-BFGS past the last eval, so a reopened
            # conformation simply submits its next geometry.
            if conf.last_eval is not None and conf.last_eval["iter"] < a.max_iter and (
                conf.status == "max_iter" or conf.status in a.reopen_statuses
            ):
                append_event(path, {"event": "reopen", "from_status": conf.status, "max_iter": a.max_iter,
                                    "max_energy_rise": a.max_energy_rise})
                conf.status = "active"
                conf.attempts = 0
                conf.lost = 0
        logger.info(f"Resumed {n_resumed} conformation logs; {len(self.queue)} not started")

    # Redis helpers -----------------------------------------------------

    def count_live_workers(self) -> int:
        return sum(1 for _ in self.r.scan_iter(match="worker:hb:*", count=1000))

    def submit(self, conf: Conformation) -> None:
        task_id = f"task:{conf.key}:{conf.iteration}:{uuid.uuid4().hex[:8]}"
        positions = conf.x.reshape(-1, 3)
        append_event(conf.path, {
            "event": "submit", "iter": conf.iteration, "task_id": task_id,
            "attempt": conf.attempts, "positions": positions.tolist(),
        })
        task = (conf.key, conf.iteration, {"z": list(conf.numbers), "pos": positions.tolist()})
        self.r.set(f"taskdata:{task_id}", pickle.dumps(task))
        self.r.lpush("global_queue", task_id)
        conf.pending = {"task_id": task_id, "iter": conf.iteration, "submitted": time.time(),
                        "attempt": conf.attempts}

    def start(self, key: int) -> Conformation:
        rec = self.db[key]
        path = conf_log_path(self.out_dir, key)
        d = rec["data"]
        append_event(path, {
            "event": "init", "lmdb_key": key, "conformation_id": rec.get("conformation_id"),
            "moses_id": rec.get("moses_id"), "smiles": rec.get("smiles"),
            "numbers": rec["numbers"], "positions": rec["positions"],
            "ref_energy": d.get("energy"), "ref_forces": d.get("forces"),
            "ref_optimal_energy": d.get("optimal_energy"), "ref_optimal_geometry": d.get("optimal_geometry"),
            # ref_* energies are atomref-shifted; eval energies are psi4 totals.
            "atomref_energy": float(self.atomrefs[rec["numbers"]].sum()),
            "lbfgs": self.lbfgs_params, "db_path": os.path.abspath(self.args.db_path),
        })
        conf = Conformation(key, path, self.lbfgs_params)
        conf.replay(read_events(path))
        self.confs[key] = conf
        return conf

    def finish(self, conf: Conformation, status: str, **extra) -> None:
        ev = conf.last_eval or {}
        append_event(conf.path, {
            "event": "done", "status": status, "iter": ev.get("iter"),
            "energy": ev.get("energy"), "fmax": ev.get("fmax"),
            "e0": conf.e0, **extra,
        })
        conf.status = status
        conf.pending = None
        logger.info(f"conf {conf.key}: {status} at iter {ev.get('iter')} "
                    f"(E-E0 {((ev.get('energy') or 0) - (conf.e0 or 0)) * HARTREE2KCAL:+.2f} kcal/mol, "
                    f"fmax {ev.get('fmax')}) {extra or ''}")

    def task_is_alive(self, task_id: str, queued: set, processing: set) -> bool:
        return task_id.encode() in queued or task_id.encode() in processing

    def snapshot_queues(self):
        queued = set(self.r.lrange("global_queue", 0, -1))
        processing = set()
        for key in self.r.scan_iter(match="processing:*", count=1000):
            processing.update(self.r.lrange(key, 0, -1))
        return queued, processing

    # Main loop ---------------------------------------------------------

    def handle_result(self, conf: Conformation, raw: dict) -> None:
        """Persist a DFT result for conf's pending task and advance it."""
        task_id = conf.pending["task_id"]
        _, step, energy, forces = pickle.loads(raw[b"data"])
        if step != conf.iteration:
            raise RuntimeError(f"conf {conf.key}: result for step {step} but at iter {conf.iteration}")
        worker = raw.get(b"worker", b"").decode() or None
        finished = float(raw.get(b"timestamp", time.time()))
        if energy is None:
            append_event(conf.path, {"event": "fail", "iter": conf.iteration, "task_id": task_id,
                                     "attempt": conf.pending["attempt"], "reason": "dft_none",
                                     "worker": worker})
            conf.attempts = conf.pending["attempt"] + 1
            conf.pending = None
            logger.warning(f"conf {conf.key} iter {conf.iteration}: DFT returned no energy "
                           f"(attempt {conf.attempts}/{self.args.max_attempts}, worker {worker})")
            if conf.attempts >= self.args.max_attempts:
                self.finish(conf, "dft_failed", failed_iter=conf.iteration)
            else:
                self.submit(conf)
        else:
            forces = np.asarray(forces, dtype=np.float64)
            ev = {
                "event": "eval", "iter": conf.iteration, "task_id": task_id, "worker": worker,
                "submitted": conf.pending["submitted"], "finished": finished,
                "positions": conf.x.reshape(-1, 3).tolist(),
                "energy": float(energy), "forces": forces.tolist(),
                "fmax": float(np.abs(forces).max()),
                "frms": float(np.sqrt(np.mean(forces ** 2))),
            }
            append_event(conf.path, ev)
            ev["time"] = time.time()
            self.eval_times.append(ev["time"])
            self.dft_seconds.append(finished - conf.pending["submitted"])
            conf.pending = None
            conf._apply_eval(ev)
            status = conf.terminal_status(self.args)
            if status is not None:
                self.finish(conf, status, **({"stop_reason": conf.stop_reason} if status == "stalled" else {}))
            else:
                self.submit(conf)
        # Results are now on disk; free Redis.
        self.r.delete(f"result:{task_id}", f"taskdata:{task_id}")

    def handle_lost(self, conf: Conformation) -> None:
        task_id = conf.pending["task_id"]
        append_event(conf.path, {"event": "fail", "iter": conf.iteration, "task_id": task_id,
                                 "attempt": conf.pending["attempt"], "reason": "lost"})
        conf.lost += 1
        logger.warning(f"conf {conf.key} iter {conf.iteration}: task {task_id} lost "
                       f"(not queued, not processing, no result); resubmitting (lost #{conf.lost})")
        conf.pending = None
        if conf.lost > self.args.max_lost:
            self.finish(conf, "dft_failed", failed_iter=conf.iteration, reason="too_many_lost")
        else:
            self.submit(conf)

    def active(self) -> List[Conformation]:
        return [c for c in self.confs.values() if c.status == "active"]

    def run(self) -> None:
        a = self.args
        last_workers = last_lost_check = last_status = last_stdout = 0.0
        while not self.stop_requested:
            try:
                now = time.time()
                if now - last_workers > 30:
                    self.n_live_workers = self.count_live_workers()
                    last_workers = now

                # Active conformations without a pending task: reopened ones, or
                # ones a crash caught between logging an eval/fail and the next
                # submit (the eval may also have been the terminal one).
                for conf in self.active():
                    if conf.pending is not None:
                        continue
                    status = conf.terminal_status(a)
                    if status is not None:
                        self.finish(conf, status)
                    elif conf.attempts >= a.max_attempts:
                        self.finish(conf, "dft_failed", failed_iter=conf.iteration)
                    else:
                        self.submit(conf)

                target = int(self.n_live_workers * a.oversubscribe)
                while self.queue and len(self.active()) < target:
                    self.submit(self.start(self.queue.pop(0)))

                active = self.active()
                if not active and not self.queue:
                    logger.info("All conformations finished.")
                    break

                # Collect results.
                pend = [c for c in active if c.pending is not None]
                pipe = self.r.pipeline(transaction=False)
                for c in pend:
                    pipe.hgetall(f"result:{c.pending['task_id']}")
                for c, raw in zip(pend, pipe.execute()):
                    if raw:
                        self.handle_result(c, raw)

                # Lost-task check: a pending task must be queued, in some worker's
                # processing list, or have a result. The reaper already requeues
                # tasks of dead workers; this catches anything else (Redis restart,
                # flushed keys, a crash between our log write and the push).
                if now - last_lost_check > a.lost_check_interval:
                    last_lost_check = now
                    old = [c for c in self.active() if c.pending is not None
                           and now - c.pending["submitted"] > a.lost_grace]
                    if old:
                        queued, processing = self.snapshot_queues()
                        for c in old:
                            tid = c.pending["task_id"]
                            if self.task_is_alive(tid, queued, processing):
                                continue
                            if self.r.exists(f"result:{tid}"):
                                continue  # landed meanwhile; collected next pass
                            self.handle_lost(c)

                if now - last_status > 60:
                    last_status = now
                    self.write_status()
                if now - last_stdout > 600:
                    last_stdout = now
                    print(self.status_line(), flush=True)  # also keeps MLSpace jobs alive

                time.sleep(a.poll_interval)
            except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError) as e:
                logger.error(f"Redis unavailable ({e}); retrying in 15 s")
                time.sleep(15)
        self.write_status()
        logger.info(self.status_line())

    # Reporting ---------------------------------------------------------

    def counts(self) -> Dict[str, int]:
        c: Dict[str, int] = {"not_started": len(self.queue)}
        for conf in self.confs.values():
            c[conf.status] = c.get(conf.status, 0) + 1
        return c

    def status_line(self) -> str:
        now = time.time()
        recent = [t for t in self.eval_times if now - t < 3600]
        span = min(3600.0, now - self.started)
        rate = len(recent) / span * 3600 if span > 0 else 0.0
        dft = np.median(self.dft_seconds[-500:]) if self.dft_seconds else float("nan")
        return (f"[{datetime.now():%Y-%m-%d %H:%M:%S}] workers={self.n_live_workers} "
                f"{self.counts()} evals_this_session={len(self.eval_times)} "
                f"rate={rate:.0f}/h median_task_turnaround={dft:.0f}s")

    def write_status(self) -> None:
        now = time.time()
        recent = [t for t in self.eval_times if now - t < 3600]
        span = min(3600.0, now - self.started)
        active = self.active()
        status = {
            "updated": datetime.now().isoformat(),
            "live_workers": self.n_live_workers,
            "counts": self.counts(),
            "evals_this_session": len(self.eval_times),
            "evals_per_hour": len(recent) / span * 3600 if span > 0 else None,
            "median_task_turnaround_s": float(np.median(self.dft_seconds[-500:])) if self.dft_seconds else None,
            "active_iterations": sorted(c.iteration for c in active),
            "max_iter": self.args.max_iter,
        }
        tmp = os.path.join(self.out_dir, "status.json.tmp")
        with open(tmp, "w") as f:
            json.dump(status, f, indent=1)
        os.replace(tmp, os.path.join(self.out_dir, "status.json"))


def parse_ids(spec: str) -> set:
    ids = set()
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            ids.update(range(int(lo), int(hi) + 1))
        elif part:
            ids.add(int(part))
    return ids


# ── Offline commands ─────────────────────────────────────────────────────


def iter_logs(out_dir: str):
    traj = os.path.join(out_dir, "traj")
    for name in sorted(os.listdir(traj)):
        if name.endswith(".jsonl"):
            yield os.path.join(traj, name), read_events(os.path.join(traj, name))


def atomref_shift(init: dict, atomrefs: np.ndarray) -> float:
    if "atomref_energy" in init:
        return init["atomref_energy"]
    return float(atomrefs[init["numbers"]].sum())  # logs written before the field existed


def run_atomrefs(out_dir: str) -> np.ndarray:
    with open(os.path.join(out_dir, "run_meta.json")) as f:
        return load_atomrefs(json.load(f)["db_path"])


def cmd_summary(args) -> None:
    atomrefs = run_atomrefs(args.out_dir)
    rows = []
    for path, events in iter_logs(args.out_dir):
        init = events[0]
        shift = atomref_shift(init, atomrefs)
        evals = [e for e in events if e["event"] == "eval"]
        done = [e for e in events if e["event"] == "done"]
        fails = [e for e in events if e["event"] == "fail"]
        row = {"lmdb_key": init["lmdb_key"], "smiles": init["smiles"], "n_atoms": len(init["numbers"]),
               "status": done[-1]["status"] if done else "active", "n_evals": len(evals),
               "n_fail": len(fails)}
        if evals:
            e0 = evals[0]["energy"]
            row.update({
                "last_iter": evals[-1]["iter"],
                "e0": e0, "e_last": evals[-1]["energy"], "e_min": min(e["energy"] for e in evals),
                "fmax_last": evals[-1]["fmax"],
                "drop_kcal": (e0 - evals[-1]["energy"]) * HARTREE2KCAL,
                "e0_minus_ref_kcal": (e0 - shift - init["ref_energy"][0]) * HARTREE2KCAL
                if init.get("ref_energy") else None,
                "last_minus_ref_optimal_kcal": (evals[-1]["energy"] - shift - init["ref_optimal_energy"][0])
                * HARTREE2KCAL if init.get("ref_optimal_energy") else None,
                "dft_seconds_median": float(np.median([e["finished"] - e["submitted"] for e in evals])),
            })
        rows.append(row)
    out = os.path.join(args.out_dir, "summary.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    statuses: Dict[str, int] = {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    n_evals = sum(r["n_evals"] for r in rows)
    print(f"{len(rows)} conformations, {n_evals} DFT evals, {sum(r['n_fail'] for r in rows)} failed attempts")
    print("status:", statuses)
    d0 = [r["e0_minus_ref_kcal"] for r in rows if r.get("e0_minus_ref_kcal") is not None]
    if d0:
        print(f"iter-0 DFT vs lmdb reference energy: median {np.median(d0):.1e}, "
              f"max |dE| = {max(map(abs, d0)):.1e} kcal/mol")
    gap = [r["last_minus_ref_optimal_kcal"] for r in rows if r.get("last_minus_ref_optimal_kcal") is not None]
    if gap:
        print(f"E_last - ref optimal (kcal/mol): median {np.median(gap):.2f}, "
              f"within 1 kcal/mol: {np.mean(np.array(gap) < 1) * 100:.1f}%")
    print(f"wrote {out}")


def cmd_export(args) -> None:
    """Write every DFT eval to an LMDB laid out like test_trajectories.lmdb.

    ``data.energy`` follows the lmdb convention (total minus atomrefs);
    ``data.energy_total`` keeps the psi4 total energy. LMDB writes are not safe
    on NFS, so the file is built on local disk and then moved into place.
    """
    atomrefs = run_atomrefs(args.out_dir)
    if os.path.exists(args.lmdb):
        sys.exit(f"{args.lmdb} exists; remove it first")
    tmp_dir = tempfile.mkdtemp(prefix="dft_lbfgs_export_")
    tmp_path = os.path.join(tmp_dir, os.path.basename(args.lmdb))
    env = lmdb.open(tmp_path, subdir=False, map_size=64 * 1024 ** 3, readonly=False, meminit=False)
    n = 0
    with env.begin(write=True) as txn:
        for path, events in iter_logs(args.out_dir):
            init = events[0]
            shift = atomref_shift(init, atomrefs)
            status = next((e["status"] for e in reversed(events) if e["event"] == "done"), "active")
            for e in events:
                if e["event"] != "eval":
                    continue
                n += 1
                rec = {
                    "smiles": init["smiles"], "moses_id": init["moses_id"],
                    "conformation_id": init["conformation_id"], "lmdb_key_initial": init["lmdb_key"],
                    "iteration": e["iter"], "status": status,
                    "positions": e["positions"], "numbers": init["numbers"],
                    "cell": [[0.0] * 3] * 3,
                    "data": {"energy": [e["energy"] - shift], "energy_total": [e["energy"]],
                             "forces": e["forces"]},
                }
                txn.put(str(n).encode(), zlib.compress(orjson.dumps(rec)))
        txn.put(b"db_length", zlib.compress(orjson.dumps(n)))
        txn.put(b"atomrefs", zlib.compress(orjson.dumps({"energy": atomrefs.tolist()})))
    env.sync()
    env.close()
    shutil.move(tmp_path, args.lmdb)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"exported {n} evals to {args.lmdb}")


# ── CLI ──────────────────────────────────────────────────────────────────


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run / resume the relaxation")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--db-path", default=DEFAULT_DB)
    r.add_argument("--n-confs", type=int, default=None, help="only the first N conformations (lmdb key order)")
    r.add_argument("--conf-ids", default=None, help="lmdb keys, e.g. '1-96,200'")
    r.add_argument("--max-iter", type=int, required=True,
                   help="max L-BFGS iterations = DFT gradients after the initial one (NNP eval: 200 env steps x 5 = 1000)")
    r.add_argument("--fmax-tol", type=float, default=1e-5,
                   help="stop when max |F| <= this (Ha/A); default = NNP eval grad_threshold")
    r.add_argument("--max-energy-rise", type=float, default=0.1,
                   help="stop as 'diverged' when E - E0 exceeds this (Ha)")
    r.add_argument("--reopen-statuses", type=lambda v: [x for x in v.split(",") if x], default=[],
                   help="also continue conformations that ended with these statuses, e.g. 'diverged,dft_failed'")
    r.add_argument("--max-attempts", type=int, default=3, help="DFT failures tolerated per geometry")
    r.add_argument("--max-lost", type=int, default=10, help="lost-task resubmits tolerated per conformation")
    # L-BFGS: defaults = configs/policy/lbfgs_evaluate.yaml + GOLF.optim.LBFGS defaults
    r.add_argument("--lr", type=float, default=1.0)
    r.add_argument("--history-size", type=int, default=100)
    r.add_argument("--tolerance-grad", type=float, default=1e-7)
    r.add_argument("--tolerance-change", type=float, default=1e-9)
    r.add_argument("--redis-host", default="localhost")
    r.add_argument("--redis-port", type=int, default=6380)
    r.add_argument("--oversubscribe", type=float, default=1.0,
                   help="conformations in flight per live worker")
    r.add_argument("--poll-interval", type=float, default=2.0)
    r.add_argument("--lost-check-interval", type=float, default=300.0)
    r.add_argument("--lost-grace", type=float, default=600.0,
                   help="only check tasks older than this (s) for being lost")

    s = sub.add_parser("summary", help="per-conformation summary.json")
    s.add_argument("--out-dir", required=True)

    e = sub.add_parser("export", help="export all evals to an LMDB")
    e.add_argument("--out-dir", required=True)
    e.add_argument("--lmdb", required=True)

    args = p.parse_args()
    if args.cmd == "summary":
        return cmd_summary(args)
    if args.cmd == "export":
        return cmd_export(args)

    os.makedirs(args.out_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(os.path.join(args.out_dir, "driver.log")),
                  logging.StreamHandler(sys.stdout)],
    )
    driver = Driver(args)

    def _stop(signum, _frame):
        logger.info(f"signal {signum}: stopping after this pass (pending tasks resume on restart)")
        driver.stop_requested = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    driver.setup()
    driver.run()


if __name__ == "__main__":
    main()
