"""Smoke test: submit N DFT tasks to Redis and wait for workers to return results.

Run on sr006 (where Redis is running):

    python scripts/test_worker.py --redis-port 6380           # 1 task (default)
    python scripts/test_worker.py --redis-port 6380 -n 36     # 36 tasks (e.g. 3 machines × 12 workers)
"""

import argparse
import time

import redis

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from distributed_dft.golf_client import add_task, get_result
from distributed_dft.utils import unpack_result


def make_ethanol_task(conf_id):
    """Ethanol (C2H5OH, 9 atoms) — heavy enough to take ~30-60s per DFT calc."""
    pyg_data = {
        "z": [6, 6, 8, 1, 1, 1, 1, 1, 1],
        "pos": [
            [-0.047, 0.573, 0.000],
            [1.431, 0.290, 0.000],
            [-0.726, -0.665, 0.000],
            [-0.278, 1.157, 0.890],
            [-0.278, 1.157, -0.890],
            [1.662, -0.295, -0.890],
            [1.662, -0.295, 0.890],
            [1.975, 1.232, 0.000],
            [-1.676, -0.459, 0.000],
        ],
    }
    return (conf_id, 0, pyg_data)


def main():
    parser = argparse.ArgumentParser(description="Smoke-test DFT worker pipeline")
    parser.add_argument("--redis-host", default="localhost")
    parser.add_argument("--redis-port", type=int, default=6380)
    parser.add_argument("-n", "--num-tasks", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=600, help="Max seconds to wait")
    args = parser.parse_args()

    r = redis.Redis(host=args.redis_host, port=args.redis_port)
    r.ping()
    print(f"Connected to Redis at {args.redis_host}:{args.redis_port}")

    task_ids = []
    for i in range(args.num_tasks):
        task_data = make_ethanol_task(conf_id=i)
        task_id = add_task(r, task_data)
        task_ids.append(task_id)

    print(f"Submitted {len(task_ids)} tasks. Queue length: {r.llen('global_queue')}")
    print("Waiting for results...\n")

    pending = {tid: time.time() for tid in task_ids}
    done = []
    failed = []

    start = time.time()
    while pending and time.time() - start < args.timeout:
        for task_id in list(pending):
            result = get_result(r, task_id)
            if result is None:
                continue
            elapsed = time.time() - pending.pop(task_id)
            conf_id, step, energy, forces, _ = unpack_result(result)
            if energy is not None:
                done.append((conf_id, elapsed, energy))
                print(f"  [OK]   conf={conf_id:4d}  {elapsed:6.1f}s  energy={energy:.8f}")
            else:
                failed.append((conf_id, elapsed))
                print(f"  [FAIL] conf={conf_id:4d}  {elapsed:6.1f}s  SCF did not converge")
        time.sleep(1)

    timed_out = list(pending)
    total = time.time() - start

    print(f"\n{'='*50}")
    print(f"Done:      {len(done)}/{args.num_tasks}")
    if failed:
        print(f"Failed:    {len(failed)} (SCF did not converge)")
    if timed_out:
        print(f"Timed out: {len(timed_out)}")
    print(f"Total:     {total:.1f}s")
    if done:
        times = [t for _, t, _ in done]
        print(f"Per task:  min={min(times):.1f}s  max={max(times):.1f}s  avg={sum(times)/len(times):.1f}s")

    if timed_out:
        sys.exit(1)


if __name__ == "__main__":
    main()
