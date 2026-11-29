try:
    from GOLF.pipelines import evaluate, train_baseline, train_GOLF
    __all__ = ["train_GOLF", "train_baseline", "evaluate"]
except Exception:
    __all__ = []
