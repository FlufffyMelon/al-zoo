import argparse
import logging
import os
from datetime import datetime


def str_to_bool(value):
    """Convert string to boolean value."""
    if value.lower() in ("true", "yes", "1"):
        return True
    elif value.lower() in ("false", "no", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected (true/false).")


def setup_logging(component_name, verbose=False, log_dir="logs", log_file=None):
    """Configure logging with file handler.

    Args:
        component_name: Name of the component (e.g., 'dft_client', 'dft_server')
        verbose: Whether to enable debug-level logging
        log_dir: Directory to store log files
        log_file: Optional specific log file path. If None, generates one with timestamp

    Returns:
        logger: Configured logger instance
    """
    # Create logger for this component
    logger = logging.getLogger(component_name)

    # Clear any existing handlers
    logger.handlers = []

    # Set the base level to capture all messages
    logger.setLevel(logging.DEBUG)

    # Prevent propagation to root logger (which prints to console by default)
    logger.propagate = False

    # Handle log file creation
    if log_file is None:
        # Create directory if it doesn't exist
        os.makedirs(log_dir, exist_ok=True)
        # log_file = os.path.join(
        #     log_dir, f"{component_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        # )
        log_file = os.path.join(log_dir, f"{component_name}.log")

    # Create file handler which logs messages
    file_handler = logging.FileHandler(log_file)

    # Set level based on verbose flag
    if verbose:
        file_handler.setLevel(logging.DEBUG)
    else:
        file_handler.setLevel(logging.INFO)

    # Create formatter and add it to the handler
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)

    # Add handler to logger
    logger.addHandler(file_handler)

    return logger


# A worker result is (conformation_id, step, energy, forces), optionally
# followed by a stress. Both arities are in circulation at once, so nothing may
# unpack one with a fixed arity.
RESULT_ARITY = 4


def unpack_result(result):
    """``(conformation_id, step, energy, forces, stress)`` from a worker result.

    The VASP worker returns a stress as a fifth element (3x3, eV/Angstrom^3);
    the psi4 worker returns a 4-tuple, because a molecule in vacuum has none,
    and so does ``dft_client`` when a calculation crashes or times out before
    the worker writes a result at all. A fixed ``a, b, c, d = result`` therefore
    breaks on one path or the other -- and would keep breaking during a rollout,
    when some hosts run the new worker and some the old.

    Pads instead: callers with no use for stress ignore the last field, and
    callers that want it get None where the worker produced none.
    """
    conformation_id, step, energy, forces = result[:RESULT_ARITY]
    stress = result[RESULT_ARITY] if len(result) > RESULT_ARITY else None
    return conformation_id, step, energy, forces, stress


def get_time():
    """Get current time in HH:MM:SS format."""
    return datetime.now().strftime("%H:%M:%S")
