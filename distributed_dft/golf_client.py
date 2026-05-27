import pickle
import uuid
from typing import Tuple, Optional


def add_task(redis_conn, task_data: Tuple, verbose: bool = False) -> str:
    """Add a task to the global queue

    Args:
        process_id: Identifier for the source process
        task_data: The DFT task data (conformation_id, step, molecule_data)
        verbose: Whether to print verbose output
    Returns:
        task_id: Unique identifier for the task
    """
    # Create a unique task ID
    conformation_id, step, _ = task_data
    task_id = f"task:{conformation_id}:{step}:{uuid.uuid4().hex[:8]}"

    # Store the task data
    redis_conn.set(f"taskdata:{task_id}", pickle.dumps(task_data))
    redis_conn.lpush("global_queue", task_id)

    if verbose:
        print(f"Added task {task_id} to global queue", flush=True)

    return task_id


def get_result(redis_conn, task_id: str, verbose: bool = False) -> Optional[Tuple]:
    """Get the result for a specific task if available

    Checks for completion flag to avoid race conditions

    Args:
        process_id: Source process identifier
        conformation_id: Conformation ID
        step: Calculation step
        verbose: Whether to print verbose output
        task_id: Optional specific task ID to look up. If provided, we'll check this exact task.

    Returns:
        Result data or None if not available
    """
    result_key = f"result:{task_id}"
    if redis_conn.exists(result_key):
        status = redis_conn.hget(result_key, "status").decode()
        result_data = redis_conn.hget(result_key, "data")
        if verbose:
            print(f"Found result for {result_key}. Status: {status}")
        return pickle.loads(result_data)

    return None
