try:
    from GOLF.pipelines import evaluate, train_baseline, train_GOLF, train_GOLF_integrated
    __all__ = ["train_GOLF", "train_GOLF_integrated", "train_baseline", "evaluate"]
except Exception:
    __all__ = []
