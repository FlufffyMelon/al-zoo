import json
import numbers
import os
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import wandb
from tabulate import tabulate


class WandbBackend:
    """Logs experiment data to Weights & Biases."""

    def init(
        self, project_name: str, exp_name: Optional[str], experiment_folder: Path
    ) -> None:
        mode = os.environ.get("WANDB_MODE", "online")
        if mode == "online":
            wandb.login()
        wandb.init(
            project=project_name,
            name=exp_name,
            save_code=True,
            config={},
            mode=mode,
        )

    def log_config(self, config: Dict[str, Any]) -> None:
        wandb.config.update(config, allow_val_change=True)

    def watch_model(self, model: Any) -> None:
        wandb.watch(model)

    def log_metrics(self, metrics: Dict[str, Any]) -> None:
        wandb.log(metrics)

    def finish(self) -> None:
        wandb.finish()


class ClearMLBackend:
    """Logs experiment data to ClearML.

    ClearML's ``report_scalar`` needs an explicit iteration; to mirror wandb's
    auto-incrementing step (the training code never passes a step), we keep an
    internal monotonic counter bumped once per ``log_metrics`` call.
    """

    def __init__(self) -> None:
        self._task = None
        self._logger = None
        self._step = 0

    def init(
        self, project_name: str, exp_name: Optional[str], experiment_folder: Path
    ) -> None:
        from clearml import Task

        self._task = Task.init(
            project_name=project_name,
            task_name=exp_name or "training",
            reuse_last_task_id=False,
        )
        self._logger = self._task.get_logger()

    def log_config(self, config: Dict[str, Any]) -> None:
        self._task.connect(config)

    def watch_model(self, model: Any) -> None:
        # ClearML auto-binds PyTorch; there is no explicit gradient-watch hook.
        pass

    def log_metrics(self, metrics: Dict[str, Any]) -> None:
        for key, value in metrics.items():
            if not isinstance(value, numbers.Number):
                continue
            if "/" in key:
                title, series = key.split("/", 1)
            else:
                title, series = "metrics", key
            self._logger.report_scalar(
                title=title, series=series, value=float(value), iteration=self._step
            )
        self._step += 1

    def finish(self) -> None:
        if self._task is not None:
            self._task.close()


class Logger:
    def __init__(
        self,
        keep_n_episodes: int,
        project_name: str,
        experiment_folder: Path,
        backend: Any,
        exp_name: Optional[str] = None,
        watch_model: bool = False,
    ):
        self.backend = backend
        self._watch_model = watch_model
        self.experiment_folder = Path(experiment_folder)
        self.experiment_folder.mkdir(parents=True, exist_ok=True)
        self.config_file = self.experiment_folder / "config.json"
        self.metrics_file = self.experiment_folder / "metrics.txt"

        self.keep_n_episodes = keep_n_episodes
        self.training_episode_number = 0

        # Episode statistics buffers
        self.training_episode_lengths: deque[float] = deque(maxlen=keep_n_episodes)
        self.training_episode_surrogate_oracle_energy_delta: deque[float] = deque(
            maxlen=keep_n_episodes
        )
        self.training_episode_dft_energy_delta: deque[float] = deque(
            maxlen=keep_n_episodes
        )
        # MVE variance metrics
        self.training_episode_done_forces_variance: deque[float] = deque(
            maxlen=keep_n_episodes
        )
        self.training_episode_done_energy_variance: deque[float] = deque(
            maxlen=keep_n_episodes
        )
        self.training_episode_criteria_forces_variance: deque[float] = deque(
            maxlen=keep_n_episodes
        )
        self.training_episode_criteria_energy_variance: deque[float] = deque(
            maxlen=keep_n_episodes
        )

        self.backend.init(project_name, exp_name, self.experiment_folder)

    def _get_metric_data(self) -> List[Tuple[str, deque[float]]]:
        """Return list of (name, data) pairs for all tracked metrics."""
        return [
            ("episode length", self.training_episode_lengths),
            (
                "episode surrogate oracle energy delta",
                self.training_episode_surrogate_oracle_energy_delta,
            ),
            ("episode dft energy delta", self.training_episode_dft_energy_delta),
            (
                "episode done forces variance",
                self.training_episode_done_forces_variance,
            ),
            (
                "episode done energy variance",
                self.training_episode_done_energy_variance,
            ),
            (
                "episode criteria forces variance",
                self.training_episode_criteria_forces_variance,
            ),
            (
                "episode criteria energy variance",
                self.training_episode_criteria_energy_variance,
            ),
        ]

    def log_dict(self, metrics: Dict[str, Any]) -> None:
        """Log metrics dictionary to the active backend."""
        self.backend.log_metrics(metrics)

    def log_config(self, config: Dict[str, Any]) -> None:
        """Record the run's hyperparameter configuration."""
        self.backend.log_config(config)

    def watch_model(self, model: Any) -> None:
        """Register the model for gradient/parameter tracking, if enabled.

        Disabled by default: checkpoints already land in the experiment folder,
        so weight logging to the experiment tracker is usually redundant.
        """
        if not self._watch_model:
            return
        self.backend.watch_model(model)

    def log(
        self,
        metrics: Dict[str, Any],
        eval: bool = False,
        metric_prefix: Optional[Dict[str, str]] = None,
    ) -> None:
        """Log metrics with training statistics to wandb and metrics file.

        Args:
            metrics: Dictionary of metrics to log.
            eval: If True, skip adding episode statistics.
            metric_prefix: Optional prefix remapping, e.g.
                ``{"train/": "al_train/"}``.  Applied to the internally-added
                episode-statistics keys (``train/…(mean|std)``).
        """
        metrics_to_log = dict(metrics)
        metrics_to_log["Total training episodes"] = self.training_episode_number

        if not eval:
            _prefix = "train/"
            if metric_prefix:
                _prefix = metric_prefix.get("train/", _prefix)
            for name, data in self._get_metric_data():
                if len(data) > 0:
                    metrics_to_log[f"{_prefix}{name}(mean)"] = np.mean(data)
                    metrics_to_log[f"{_prefix}{name}(std)"] = np.std(data)

        # Write to metrics file
        with self.metrics_file.open("a") as f:
            json.dump(metrics_to_log, f)
            f.write("\n")

        self.log_dict(metrics_to_log)

    def print_stats(self, additional_metrics: Optional[Dict[str, Any]] = None) -> None:
        """Print formatted statistics table for the current training session."""
        headers = ["Metric", "Mean", "Std Dev"]
        table_data = []

        # Add tracked metrics
        for name, data in self._get_metric_data():
            if len(data) > 0:
                table_data.append(
                    [name.capitalize(), f"{np.mean(data):.4f}", f"{np.std(data):.4f}"]
                )

        # Add additional metrics if provided
        if additional_metrics:
            eval_metrics, other_metrics = self._split_eval_metrics(additional_metrics)
            table_data.extend(self._format_other_metrics(other_metrics))
            table_data.extend(self._format_eval_metrics(eval_metrics))

        table_data.append(
            ["Total training episodes", self.training_episode_number, "N/A"]
        )

        self._print_table(table_data, headers)

    def _split_eval_metrics(
        self, metrics: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Split metrics into eval (prefixed with 'eval/') and other metrics."""
        eval_metrics = {
            k: v
            for k, v in metrics.items()
            if isinstance(k, str) and k.startswith("eval/")
        }
        other_metrics = {
            k: v
            for k, v in metrics.items()
            if not (isinstance(k, str) and k.startswith("eval/"))
        }
        return eval_metrics, other_metrics

    def _format_other_metrics(self, metrics: Dict[str, Any]) -> List[List]:
        """Format non-eval metrics for table display."""
        rows = []
        for name, value in metrics.items():
            if "mean" in name:
                std_key = name.replace("(mean)", "(std)")
                std = metrics.get(std_key, "N/A")
                display_name = name.split("(mean)")[0].capitalize()
                rows.append(
                    [
                        display_name,
                        f"{value:.4f}",
                        f"{std:.4f}" if isinstance(std, (int, float)) else std,
                    ]
                )
            elif "std" not in name and isinstance(value, (int, float)):
                rows.append([name.capitalize(), f"{value:.4f}", "N/A"])
        return rows

    def _format_eval_metrics(self, metrics: Dict[str, Any]) -> List[List]:
        """Format eval metrics for table display."""
        if not metrics:
            return []

        rows = [["Evaluation metrics", "", ""]]  # Section header
        for name, value in sorted(metrics.items()):
            display_name = name.replace("eval/", "").split("(mean)")[0]
            if "(mean)" in name:
                std_key = name.replace("(mean)", "(std)")
                std = metrics.get(std_key)
                std_str = f"{std:.4f}" if isinstance(std, (int, float)) else "N/A"
                rows.append([display_name, f"{value:.4f}", std_str])
            elif "(std)" not in name:
                rows.append([display_name, f"{value:.4f}", "N/A"])
        return rows

    def _print_table(self, table_data: List[List], headers: List[str]) -> None:
        """Print formatted table with headers."""
        print("\n" + "=" * 60)
        print(f"Training Statistics (Last {self.keep_n_episodes} Episodes)")
        print("=" * 60)
        print(tabulate(table_data, headers=headers, tablefmt="fancy_grid"))
        print("=" * 60 + "\n")

    # Episode statistics update methods

    def update_training_episodes_statistics(
        self, episode_length: float, episode_energy_delta: float
    ) -> None:
        """Update episode length and energy delta statistics."""
        self.training_episode_number += 1
        self.training_episode_lengths.append(episode_length)
        self.training_episode_surrogate_oracle_energy_delta.append(episode_energy_delta)

    def update_dft_energy_delta_statistics(
        self, episode_dft_energy_delta: np.ndarray
    ) -> None:
        """Update DFT energy delta statistics."""
        self.training_episode_dft_energy_delta.extend(episode_dft_energy_delta.tolist())

    def update_dones_variance_statistics(
        self, episode_forces_variance: np.ndarray, episode_energy_variance: np.ndarray
    ) -> None:
        """Update done condition variance statistics."""
        self.training_episode_done_forces_variance.extend(
            episode_forces_variance.tolist()
        )
        self.training_episode_done_energy_variance.extend(
            episode_energy_variance.tolist()
        )

    def update_criteria_variance_statistics(
        self, episode_forces_variance: np.ndarray, episode_energy_variance: np.ndarray
    ) -> None:
        """Update criteria variance statistics."""
        self.training_episode_criteria_forces_variance.extend(
            episode_forces_variance.tolist()
        )
        self.training_episode_criteria_energy_variance.extend(
            episode_energy_variance.tolist()
        )
