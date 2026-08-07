import warnings

try:
    from GOLF.pipelines import evaluate, train_baseline, train_GOLF

    __all__ = ["train_GOLF", "train_baseline", "evaluate"]
except Exception as err:  # noqa: BLE001 - the optional-dependency path
    # Keep `import GOLF` working when an optional dependency is absent (the DFT
    # workers import GOLF.env without the training stack), but do not swallow
    # the reason: bare `except` turned "No module named 'redis'" into a
    # baffling "cannot import name 'train_baseline' from 'GOLF'" at the call
    # site, which is a miserable way to discover a missing package.
    warnings.warn(
        f"GOLF training entry points unavailable: {type(err).__name__}: {err}. "
        "Install the training dependencies (see requirements.txt) if you meant "
        "to run a training or evaluation job.",
        ImportWarning,
        stacklevel=2,
    )
    __all__ = []
