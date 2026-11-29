"""Reaper: requeues DFT tasks abandoned by dead workers.

Runs on the head node alongside Redis (under supervisord). Every ``--interval``
seconds it scans ``processing:*`` keys. For each key whose owning worker no
longer has a live heartbeat (``worker:hb:<id>`` expired), it moves the in-flight
task ids back to ``global_queue`` so another worker picks them up.
"""

import argparse
import logging
import time

import redis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("dft_reaper")

GLOBAL_QUEUE = "global_queue"


def requeue_orphans(r: redis.Redis) -> tuple:
    requeued = dropped = 0
    for proc_key in r.scan_iter(match="processing:*", count=100):
        worker_id = proc_key.decode().split("processing:", 1)[1]
        if r.exists(f"worker:hb:{worker_id}"):
            continue  # worker still alive

        # Worker is dead: salvage its in-flight tasks.
        while True:
            raw = r.lpop(proc_key)
            if raw is None:
                break
            task_id = raw.decode()
            if r.exists(f"result:{task_id}"):
                dropped += 1
                continue  # already finished before the worker died
            if not r.exists(f"taskdata:{task_id}"):
                dropped += 1
                continue  # payload expired, nothing to recompute
            r.rpush(GLOBAL_QUEUE, raw)
            requeued += 1
            logger.info(f"Requeued orphaned task {task_id} from dead worker {worker_id}")
        r.delete(proc_key)
    return requeued, dropped


def main():
    parser = argparse.ArgumentParser(
        description="Requeue DFT tasks abandoned by dead workers"
    )
    parser.add_argument("--redis-host", default="localhost")
    parser.add_argument("--redis-port", type=int, default=6380)
    parser.add_argument(
        "--interval",
        type=float,
        default=15.0,
        help="Seconds between reaper scans",
    )
    args = parser.parse_args()

    r = redis.Redis(host=args.redis_host, port=args.redis_port, protocol=2)
    logger.info(
        f"Reaper started: watching {args.redis_host}:{args.redis_port} every {args.interval}s"
    )

    while True:
        try:
            requeued, dropped = requeue_orphans(r)
            if requeued or dropped:
                logger.info(f"Reaper pass: requeued={requeued}, dropped={dropped}")
        except redis.exceptions.RedisError as e:
            logger.warning(f"Redis error: {e}")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
