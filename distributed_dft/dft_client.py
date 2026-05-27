import argparse
import os
import logging
import tempfile
import time
import pickle
import subprocess
import traceback
import uuid
from typing import Optional, Tuple, Any

import redis

# Import task definitions and utilities
from distributed_dft.utils import setup_logging, str_to_bool

# Create a logger for this module
logger = logging.getLogger("dft_client")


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
        A tuple containing (conformation_id, step, energy, forces) where energy and forces
        may be None if the calculation did not converge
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

        # Propagate per-instance Psi4 scratch directory if set
        scratch_dir = os.environ.get("PSI4_SCRATCH_DIR")
        if scratch_dir:
            env["PSI4_SCRATCH_DIR"] = scratch_dir

        # Run the DFT worker as a subprocess
        completed_process = subprocess.run(
            [
                "python",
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
            timeout=timeout_seconds,
            env=env,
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
            conf_id, stp, energy, gradient = result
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
                    f"Client {client_id}: Task {conf_id} (step={stp}) did not converge"
                )
    except subprocess.TimeoutExpired as e:
        # Handle calculation timeout
        elapsed_time = time.time() - start_time
        logger.error(
            f"Client {client_id}: DFT calculation timed out for task {conformation_id} (step={step}) after {elapsed_time:.2f} seconds: {e}"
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

    # Clean up temporary files
    try:
        os.remove(task_path)
        os.remove(result_path)
    except Exception as e:
        logger.error(f"Client {client_id}: Error cleaning up temporary files: {e}")
        pass

    return result


def get_next_task(redis_conn) -> Tuple[Optional[str], Optional[Tuple]]:
    """Get the next task from the global queue

    Returns:
        (task_id, task_data) tuple or (None, None) if no tasks
    """
    task_id = redis_conn.rpop("global_queue")

    if task_id:
        logger.info(f"Found task: {task_id.decode()}")
        # Get the task data
        task_data = redis_conn.get(f"taskdata:{task_id.decode()}")
        if task_data:
            return task_id.decode(), pickle.loads(task_data)

    # No tasks found in global queue
    return None, None


def store_result(redis_conn, task_id: str, result: Tuple) -> None:
    """Store the result of a completed task with status tracking

    Args:
        task_id: The task identifier
        result: The calculation result
    """
    result_key = f"result:{task_id}"

    # Determine status based on result content
    _, _, energy, _ = result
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
        energy = pickle.loads(data)[2]
        logger.info(f"Result for task {task_id} exists. The energy is {energy}")
    else:
        logger.info(f"Could not store result for task {task_id}")

    # Set expiration on task data instead of deleting it immediately
    # This ensures the data remains available for some time if needed
    redis_conn.expire(f"taskdata:{task_id}", 3600)  # 1 hour TTL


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

    # Set up Redis and task manager
    redis_conn = redis.Redis(host=redis_host, port=redis_port)

    # Verify Redis availability
    try:
        redis_conn.ping()
    except redis.exceptions.RedisError as e:
        logger.error(f"Failed to reach Redis at {redis_host}:{redis_port}: {e}")
        raise RuntimeError(f"Redis is unavailable at {redis_host}:{redis_port}") from e

    worker_id = f"{os.uname().nodename}_{os.getpid()}"
    logger.info(f"Starting worker {worker_id} with {num_threads} threads")

    # Set environment variables for DFT calculations
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)

    # Main processing loop
    while True:
        # Get a task using round-robin
        task_id, task_data = get_next_task(redis_conn)

        if task_id:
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

            # Store the result
            store_result(redis_conn, task_id, result)
            logger.info(f"Task {task_id} completed and result stored")
        else:
            logger.debug("No tasks available, sleeping for 60 seconds")
            # No tasks available, sleep for a bit
            time.sleep(60)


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
