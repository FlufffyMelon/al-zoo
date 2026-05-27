import argparse
import os
import time

import redis
from distributed_dft.queue_manager import TaskQueueManager
from distributed_dft.utils import setup_logging


def recover_stale_tasks(self) -> int:
    """Check for stale tasks and requeue them

    Returns:
        Number of tasks recovered
    """
    recovered = 0

    # Find processing tasks that are about to expire
    processing_keys = self.redis.keys("processing:task:*")

    for key in processing_keys:
        # Check TTL - if low, the worker might have died
        ttl = self.redis.ttl(key)
        if 0 < ttl < 60:  # Less than 1 minute left
            task_id = key.decode().split(":", 1)[1]
            self.logger.warning(f"Recovering stale task {task_id}")

            # Get task data
            task_data = self.redis.get(f"taskdata:{task_id}")
            if task_data:
                # Extract process ID from task_id (format: task:process_id:conf_id:step:uuid)
                parts = task_id.split(":")
                if len(parts) >= 3:
                    process_id = parts[1]

                    # Re-queue the task
                    self.redis.lpush(f"queue:{process_id}", task_id)

                    # Remove the processing marker
                    self.redis.delete(key)

                    self.logger.info(
                        f"Requeued stale task {task_id} to queue:{process_id}"
                    )
                    recovered += 1

    return recovered


def get_queue_stats(self) -> dict:
    """Get statistics about all queues

    Returns:
        Dictionary with queue statistics
    """
    stats = {"total_queues": 0, "queues": {}, "processing": 0, "total_tasks": 0}

    # Get all process queues
    process_queues = list(self.redis.smembers(self.process_queues_key))
    stats["total_queues"] = len(process_queues)

    # Get current index
    current_index = int(self.redis.get(self.current_queue_index_key) or 0)
    stats["current_queue_index"] = current_index

    # Get stats for each queue
    for queue_key in process_queues:
        queue_name = queue_key.decode()
        process_id = queue_name.split(":", 1)[1] if ":" in queue_name else queue_name

        queue_length = self.redis.llen(queue_key)
        stats["queues"][process_id] = {"pending": queue_length}
        stats["total_tasks"] += queue_length

    # Count processing tasks
    processing_count = len(self.redis.keys("processing:task:*"))
    stats["processing"] = processing_count

    return stats


def recovery_loop(task_manager: TaskQueueManager, logger, interval: int = 60):
    """
    Background loop that recovers stale tasks

    Args:
        task_manager: TaskQueueManager instance
        logger: Logger instance
        interval: Check interval in seconds
    """
    while True:
        try:
            # Recover stale tasks
            recovered = task_manager.recover_stale_tasks()
            if recovered > 0:
                logger.info(f"Recovered {recovered} stale tasks")

            # Get queue statistics for logging
            stats = task_manager.get_queue_stats()
            if stats["total_tasks"] > 0 or stats["processing"] > 0:
                logger.info(
                    f"Queue stats: {stats['total_tasks']} pending, {stats['processing']} processing"
                )
        except Exception as e:
            logger.error(f"Error in recovery loop: {e}")

        # Sleep for the specified interval
        time.sleep(interval)


def monitor_queues(
    redis_host: str = "localhost",
    redis_port: int = 6379,
    interval: int = 5,
    verbose: bool = False,
    background_only: bool = False,
):
    """
    Monitor queue status, active tasks, and workers

    Args:
        redis_host: Redis hostname or IP
        redis_port: Redis port
        interval: Update interval in seconds
        verbose: Whether to show detailed information
        background_only: Run only the recovery loop without UI display
    """
    # Set up logging
    logger = setup_logging("dft_monitor", verbose=verbose)

    # Connect to Redis
    redis_client = redis.Redis(host=redis_host, port=redis_port)

    try:
        # Test connection
        redis_client.ping()
    except redis.ConnectionError:
        logger.error(f"Could not connect to Redis at {redis_host}:{redis_port}")
        return

    # Create task queue manager
    task_manager = TaskQueueManager(redis_client)

    # If in background only mode, just run the recovery loop
    if background_only:
        logger.info(
            f"Starting recovery loop in background mode (interval: {interval}s)"
        )
        recovery_loop(task_manager, logger, interval)
        return

    # Interactive monitor loop
    try:
        while True:
            # Clear screen
            os.system("clear" if os.name == "posix" else "cls")

            # Get statistics
            stats = task_manager.get_queue_stats()

            # Get worker information
            worker_keys = redis_client.keys("processing:task:*")
            active_workers = {}

            for key in worker_keys:
                worker_id = redis_client.get(key)
                if worker_id:
                    worker_id = worker_id.decode()
                    if worker_id not in active_workers:
                        active_workers[worker_id] = 1
                    else:
                        active_workers[worker_id] += 1

            # Print summary
            print(f"DFT Queue Monitor - {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Redis: {redis_host}:{redis_port}")
            print("-" * 50)
            print(f"Total queues: {stats['total_queues']}")
            print(f"Total pending tasks: {stats['total_tasks']}")
            print(f"Currently processing: {stats['processing']}")
            print(f"Active workers: {len(active_workers)}")
            print("-" * 50)

            # Print queue details
            if stats["total_queues"] > 0:
                print("\nQueue Status:")
                print("-" * 50)

                for process_id, queue_info in stats["queues"].items():
                    print(
                        f"Process {process_id}: {queue_info['pending']} pending tasks"
                    )

                # Show which queue will be served next
                if "current_queue_index" in stats:
                    current_index = stats["current_queue_index"]
                    process_queues = list(redis_client.smembers("dft:process_queues"))
                    if process_queues and current_index < len(process_queues):
                        next_queue = process_queues[
                            current_index % len(process_queues)
                        ].decode()
                        process_id = (
                            next_queue.split(":", 1)[1]
                            if ":" in next_queue
                            else next_queue
                        )
                        print(f"\nNext queue to be served: {process_id}")

            # Print worker details
            if len(active_workers) > 0:
                print("\nActive Workers:")
                print("-" * 50)

                for worker_id, task_count in active_workers.items():
                    print(f"{worker_id}: {task_count} active tasks")

            # Recovery check
            recovered = task_manager.recover_stale_tasks()
            if recovered > 0:
                print(f"\nRecovered {recovered} stale tasks!")

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\nMonitor stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DFT Queue Monitor")
    parser.add_argument(
        "--redis-host", type=str, default="localhost", help="Redis hostname or IP"
    )
    parser.add_argument("--redis-port", type=int, default=6379, help="Redis port")
    parser.add_argument(
        "--interval", type=int, default=5, help="Update interval in seconds"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Show detailed information"
    )
    parser.add_argument(
        "--background-only",
        action="store_true",
        help="Run only task recovery in background without UI",
    )

    args = parser.parse_args()

    monitor_queues(
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        interval=args.interval,
        verbose=args.verbose,
        background_only=args.background_only,
    )
