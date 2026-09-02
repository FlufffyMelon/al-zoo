import argparse
import os
import logging
import tempfile
import threading
import time
import pickle
import shutil
import signal
import subprocess
import sys
import traceback
import uuid
from typing import Optional, Tuple, Any

import redis

# Import task definitions and utilities
from distributed_dft.utils import setup_logging, str_to_bool, unpack_result

# Create a logger for this module
logger = logging.getLogger("dft_client")

# Heartbeat: a worker refreshes worker:hb:<id> every HEARTBEAT_INTERVAL seconds
# with a TTL of HEARTBEAT_TTL. If the process dies, the key expires and the
# reaper requeues whatever task the worker was holding. TTL must comfortably
# exceed the interval so a busy-but-alive worker is never considered dead.
HEARTBEAT_INTERVAL = 30
HEARTBEAT_TTL = 90

# How long brpoplpush blocks waiting for a task before looping (seconds).
CLAIM_TIMEOUT = 10


def _kill_process_group(process: "subprocess.Popen", logger) -> None:
    """Terminate the worker and every process it launched.

    The worker shells out to mpiexec, which forks the MPI ranks. Killing only
    the worker leaves those ranks running; because start_new_session puts the
    worker in its own process group, signalling the group reaches all of them.
    """
    try:
        pgid = os.getpgid(process.pid)
    except ProcessLookupError:
        return

    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace)
            break
        except subprocess.TimeoutExpired:
            logger.warning(
                f"DFT worker group {pgid} survived {signal.Signals(sig).name}; escalating"
            )
    try:
        process.communicate(timeout=5)
    except Exception:  # noqa: BLE001 - best effort cleanup
        pass


def run_dft_worker(
    task: Tuple[int, int, dict],
    num_threads: int,
    temp_dir: str,
    timeout_seconds: int = 600,
    dft_script_path: Optional[str] = None,
    client_id: Optional[int] = None,
) -> Tuple[int, int, Optional[float], Optional[Any]]:
    """Run the DFT worker locally to process a task.

    Executes the DFT worker script as a subprocess to calculate energy and forces
    for the provided molecular geometry.

    Args:
        task: A tuple containing (conformation_id, step, pyg_data_dict) where:
             - conformation_id: Unique identifier for the molecular conformation
             - step: Current optimization step number
             - pyg_data_dict: Dictionary containing molecular data with Python lists (not tensors)
                              Must have 'z' (atomic numbers) and 'pos' (coordinates) keys
        num_threads: Number of CPU threads to use for the calculation
        temp_dir: Temporary directory to store task and result files
        timeout_seconds: Maximum time allowed for calculation (in seconds)
        dft_script_path: Optional path to the DFT worker script
        client_id: Optional client identifier to use in generated filenames

    Returns:
        Whatever the worker wrote: (conformation_id, step, energy, forces), with
        the VASP worker appending a stress (3x3, eV/Angstrom^3) as a fifth
        element. Energy and forces are None if the calculation did not converge,
        and this is the 4-element form when the worker never got that far.
        Unpack with distributed_dft.utils.unpack_result rather than by arity.
    """
    conformation_id, step, pyg_data_dict = task

    # Determine the path to the DFT worker script
    if dft_script_path is None:
        dir_path = os.path.dirname(os.path.abspath(__file__))
        dft_script_path = os.path.join(dir_path, "worker.py")

    # Create task and result files with unique names
    unique_id = uuid.uuid4().hex[:8]
    task_path = os.path.join(temp_dir, f"dft_task_{client_id}_{unique_id}.pkl")
    result_path = os.path.join(temp_dir, f"dft_result_{client_id}_{unique_id}.pkl")

    # Per-call psi4 scratch subdir, cleaned up by the parent after the subprocess
    # returns so leftover scratch never accumulates even if the child crashes.
    base_scratch = os.environ.get("PSI4_SCRATCH_DIR")
    call_scratch = None
    if base_scratch:
        call_scratch = os.path.join(base_scratch, f"{client_id}_{unique_id}")
        os.makedirs(call_scratch, exist_ok=True)

    # Write task data
    with open(task_path, "wb") as f:
        pickle.dump(task, f)

    # Create empty result file
    with open(result_path, "wb") as f:
        pass

    # Default result in case of failure
    result = (conformation_id, step, None, None)
    start_time = time.time()

    try:
        logger.info(
            f"Running DFT calculation for task {conformation_id} (step={step}) with {num_threads} threads"
        )

        # Set environment variables to limit thread usage in third-party libraries
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(num_threads)
        env["MKL_NUM_THREADS"] = str(num_threads)
        env["OPENBLAS_NUM_THREADS"] = str(num_threads)

        # Point the child at its dedicated per-call scratch subdir
        if call_scratch:
            env["PSI4_SCRATCH_DIR"] = call_scratch

        # Run the DFT worker as a subprocess.
        #
        # Popen rather than subprocess.run, and start_new_session so the child
        # leads its own process group: on timeout, run() would kill only the
        # direct child (mpiexec) and the MPI ranks it spawned would survive as
        # orphans. Observed VASP ranks still running 3492s after a 600s timeout,
        # several per host, quietly eating the cores the next task needs.
        completed_process = subprocess.Popen(
            [
                # sys.executable, not "python": the worker must run under the
                # same interpreter as the client, and some images (the VASP
                # container among them) ship only `python3`, so a bare "python"
                # fails with FileNotFoundError before the calculation starts.
                sys.executable,
                dft_script_path,
                "--task_path",
                task_path,
                "--result_path",
                result_path,
                "--num_threads",
                str(num_threads),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            stdout_data = completed_process.communicate(timeout=timeout_seconds)[0]
        except subprocess.TimeoutExpired:
            _kill_process_group(completed_process, logger)
            raise
        completed_process = subprocess.CompletedProcess(
            args=completed_process.args,
            returncode=completed_process.returncode,
            stdout=stdout_data,
        )

        # Log stdout from worker process at debug level
        logger.debug(
            f"DFT worker returncode={completed_process.returncode}\nWorker stdout:\n{completed_process.stdout}"
        )

        # Only load the result if the process completed successfully
        if completed_process.returncode == 0:
            with open(result_path, "rb") as file_obj:
                result = pickle.load(file_obj)

            # Log results at appropriate levels
            conf_id, stp, energy, gradient, _ = unpack_result(result)
            elapsed_time = time.time() - start_time
            logger.info(
                f"Task {conf_id} (step={stp}) completed in {elapsed_time:.2f} seconds"
            )

            if energy is not None:
                logger.info(
                    f"Client {client_id}: Task {conf_id} (step={stp}) energy: {energy}"
                )
            else:
                logger.warning(
                    f"FAIL_SCF Client {client_id}: Task {conf_id} (step={stp}) did not converge (returncode 0, energy None)"
                )
        else:
            elapsed_time = time.time() - start_time
            logger.error(
                f"FAIL_CRASH Client {client_id}: Task {conformation_id} (step={step}) subprocess exited with returncode {completed_process.returncode} after {elapsed_time:.2f} seconds"
            )
            logger.debug(f"Worker stdout tail:\n{completed_process.stdout[-2000:]}")
    except subprocess.TimeoutExpired as e:
        # Handle calculation timeout
        elapsed_time = time.time() - start_time
        logger.error(
            f"FAIL_TIMEOUT Client {client_id}: DFT calculation timed out for task {conformation_id} (step={step}) after {elapsed_time:.2f} seconds: {e}"
        )
        if e.stdout is not None:
            logger.debug(f"Worker stdout:\n{e.stdout.decode('utf-8')}")
        if e.stderr is not None:
            logger.debug(f"Worker stderr:\n{e.stderr.decode('utf-8')}")
    except Exception as e:
        # Handle other exceptions
        elapsed_time = time.time() - start_time
        logger.error(
            f"Client {client_id}: Error processing task {conformation_id} (step={step}) after {elapsed_time:.2f} seconds: {e}"
        )
        logger.debug(traceback.format_exc())

    # Clean up temporary files and this call's scratch directory
    try:
        os.remove(task_path)
        os.remove(result_path)
        if call_scratch is not None:
            shutil.rmtree(call_scratch, ignore_errors=True)
    except Exception as e:
        logger.error(f"Client {client_id}: Error cleaning up temporary files: {e}")
        pass

    return result


def claim_task(
    redis_conn, processing_key: str, timeout: int
) -> Tuple[Optional[str], Optional[Tuple]]:
    """Atomically claim the next task from the global queue.

    Uses ``BRPOPLPUSH`` to move a task id from ``global_queue`` into the worker's
    own ``processing_key`` list in a single atomic step. The id stays in that
    list until the worker acks it (see ``ack_task``); if the worker dies first,
    the reaper finds the id there and puts it back on the global queue, so no
    task is silently lost.

    Returns:
        (task_id, task_data) or (None, None) if no task arrived within ``timeout``.
    """
    raw_id = redis_conn.brpoplpush("global_queue", processing_key, timeout=timeout)
    if raw_id is None:
        return None, None

    task_id = raw_id.decode()
    task_data = redis_conn.get(f"taskdata:{task_id}")
    if task_data is None:
        # Task payload expired or was removed: drop the dangling id and skip.
        logger.warning(f"No taskdata for {task_id}; dropping from {processing_key}")
        redis_conn.lrem(processing_key, 1, task_id)
        return None, None

    logger.info(f"Claimed task: {task_id}")
    return task_id, pickle.loads(task_data)


def ack_task(redis_conn, processing_key: str, task_id: str) -> None:
    """Remove a finished task id from the worker's processing list."""
    redis_conn.lrem(processing_key, 1, task_id)


def store_result(redis_conn, task_id: str, result: Tuple) -> None:
    """Store the result of a completed task with status tracking

    Args:
        task_id: The task identifier
        result: The calculation result
    """
    result_key = f"result:{task_id}"

    # Determine status based on result content
    _, _, energy, _, _ = unpack_result(result)
    status = "complete" if energy is not None else "failed"
    mapping = {
        "data": pickle.dumps(result),
        "status": status,
        "timestamp": str(time.time()),
    }

    logger.info(f"Storing result for task {task_id}")
    redis_conn.hset(result_key, mapping=mapping)
    redis_conn.expire(result_key, 86400)  # 1 day TTL

    # check if the result_key exists in redis database
    if redis_conn.exists(result_key):
        data = redis_conn.hget(result_key, "data")
        energy = unpack_result(pickle.loads(data))[2]
        logger.info(f"Result for task {task_id} exists. The energy is {energy}")
    else:
        logger.info(f"Could not store result for task {task_id}")

    # Set expiration on task data instead of deleting it immediately
    # This ensures the data remains available for some time if needed
    redis_conn.expire(f"taskdata:{task_id}", 3600)  # 1 hour TTL


def _heartbeat_loop(redis_conn, hb_key: str, stop_event: threading.Event) -> None:
    """Refresh the worker's heartbeat key until ``stop_event`` is set."""
    while not stop_event.is_set():
        try:
            redis_conn.set(hb_key, time.time(), ex=HEARTBEAT_TTL)
        except redis.exceptions.RedisError as e:
            logger.warning(f"Heartbeat update failed: {e}")
        stop_event.wait(HEARTBEAT_INTERVAL)


def _wait_for_redis(redis_conn, redis_host: str, redis_port: int) -> None:
    """Block until Redis answers a ping.

    Workers are started by supervisord alongside the SSH tunnel, so Redis may
    be momentarily unreachable at boot. Rather than crash-loop, wait for it.
    """
    while True:
        try:
            redis_conn.ping()
            return
        except redis.exceptions.RedisError as e:
            logger.warning(
                f"Redis at {redis_host}:{redis_port} not reachable yet ({e}); retrying in 5s"
            )
            time.sleep(5)


def start_client(
    redis_host: str,
    redis_port: int,
    num_threads: int,
    timeout_seconds: int = 600,
    dft_script_path: Optional[str] = None,
    client_id: Optional[str] = None,
    verbose: bool = False,
    log_dir: str = "logs",
    client_dir: Optional[str] = None,
) -> None:
    """
    Start a DFT client that connects to Redis, processes tasks, and sends results back.

    This is the main entry point for the client. It initializes the client, sets up logging,
    and starts a worker loop to process DFT tasks.

    Args:
        redis_host: Hostname or IP of the Redis server
        redis_port: Port of the Redis server
        num_threads: Number of CPU threads to use for DFT calculations
        timeout_seconds: Timeout for DFT calculations in seconds
        dft_script_path: Path to the DFT worker script
        client_id: Optional client ID to use (if None, generate one)
        verbose: Whether to enable debug-level logging
        log_dir: Directory to store log files
        client_dir: Optional custom directory for client temporary files
    """
    # Configure logging
    global logger
    logger = setup_logging(f"{client_id}", verbose=verbose, log_dir=log_dir)

    logger.info(f"Starting DFT client {client_id} with {num_threads} threads")

    # Set up client-specific temporary directory
    if client_dir is None:
        # Create a path like /tmp/dft_clients/dft_client_hostname-pid/
        base_temp_dir = os.path.join(tempfile.gettempdir(), "dft_clients")
        client_temp_dir = os.path.join(base_temp_dir, f"{client_id}")
    else:
        # Use the specified directory
        client_temp_dir = os.path.join(client_dir, f"{client_id}")

    # Create the directory if it doesn't exist
    os.makedirs(client_temp_dir, exist_ok=True)

    logger.debug(
        f"Created temporary directory for client {client_id}: {client_temp_dir}"
    )

    # Set up Redis and wait until it is reachable (tunnel may still be coming up)
    redis_conn = redis.Redis(host=redis_host, port=redis_port, protocol=2)
    _wait_for_redis(redis_conn, redis_host, redis_port)

    # A unique id per *process incarnation* (not just per slot): if supervisord
    # restarts this worker, the new run gets a fresh processing list, and the
    # reaper cleans up the dead incarnation's list independently.
    worker_id = f"{client_id}-{uuid.uuid4().hex[:6]}"
    processing_key = f"processing:{worker_id}"
    hb_key = f"worker:hb:{worker_id}"
    logger.info(f"Worker {worker_id} ready with {num_threads} threads")

    # Set the first heartbeat synchronously *before* claiming anything, so the
    # reaper never sees a processing entry without a matching heartbeat.
    redis_conn.set(hb_key, time.time(), ex=HEARTBEAT_TTL)
    stop_event = threading.Event()
    hb_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(redis_conn, hb_key, stop_event),
        daemon=True,
    )
    hb_thread.start()

    # Set environment variables for DFT calculations
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)

    try:
        # Main processing loop
        while True:
            task_id, task_data = claim_task(
                redis_conn, processing_key, CLAIM_TIMEOUT
            )

            if task_id is None:
                # No task arrived within CLAIM_TIMEOUT; loop and wait again.
                continue

            logger.info(f"Worker {worker_id} processing task {task_id}")

            # Process the task
            result = run_dft_worker(
                task_data,
                num_threads=num_threads,
                temp_dir=client_temp_dir,
                timeout_seconds=timeout_seconds,
                dft_script_path=dft_script_path,
                client_id=client_id,
            )

            # Store the result, then ack so the reaper won't requeue it
            store_result(redis_conn, task_id, result)
            ack_task(redis_conn, processing_key, task_id)
            logger.info(f"Task {task_id} completed and result stored")
    finally:
        stop_event.set()
        try:
            redis_conn.delete(hb_key)
        except redis.exceptions.RedisError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DFT Client for distributed calculations using Redis"
    )
    parser.add_argument(
        "--redis-host", type=str, default="localhost", help="Redis hostname or IP"
    )
    parser.add_argument("--redis-port", type=int, default=6379, help="Redis port")
    parser.add_argument(
        "--num-threads", type=int, required=True, help="Number of CPU threads to use"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Timeout for DFT calculations in seconds",
    )
    parser.add_argument("--dft-script", type=str, help="Path to the DFT worker script")
    parser.add_argument(
        "--client-id", type=int, default=None, help="Optional custom client ID"
    )
    parser.add_argument(
        "--verbose",
        type=str_to_bool,
        default=False,
        help="Enable verbose (debug) logging (true/false)",
    )
    parser.add_argument(
        "--log-dir", type=str, default="logs", help="Directory to store log files"
    )
    parser.add_argument(
        "--client-dir",
        type=str,
        default=None,
        help="Custom directory for client temporary files",
    )

    args = parser.parse_args()

    # Get client ID first
    hostname = os.uname().nodename
    if args.client_id is None:
        pid = os.getpid()
        client_id = f"{hostname}-{pid}"
    else:
        client_id = f"{hostname}-client-{args.client_id}"

    # Start client with all arguments
    start_client(
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        num_threads=args.num_threads,
        timeout_seconds=args.timeout,
        dft_script_path=args.dft_script,
        client_id=client_id,
        verbose=args.verbose,
        log_dir=args.log_dir,
        client_dir=args.client_dir,
    )
