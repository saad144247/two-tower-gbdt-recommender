from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator
import yaml

import mlflow


def _flatten_params(d: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    items: dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.update(_flatten_params(v, new_key, sep=sep))
        elif isinstance(v, (list, tuple)):
            items[new_key] = ",".join(str(x) for x in v)
        else:
            items[new_key] = v
    return items


def _sanitize_metric_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.\-/ ]+", "_", str(name)).strip()
    return cleaned or "metric"


@dataclass
class MLflowExperimentTracker:
    """Wrapper around MLflow for parameter, metric, and artifact logging."""

    tracking_uri: str
    experiment_name: str
    run_name: str = "two_stage_run"
    log_models: bool = True

    def configure(self) -> None:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        if self.tracking_uri.startswith("file:"):
            local_dir = Path(self.tracking_uri.removeprefix("file:"))
            local_dir.mkdir(parents=True, exist_ok=True)
        elif self.tracking_uri.startswith("sqlite:///"):
            db_rel_path = self.tracking_uri.removeprefix("sqlite:///")
            if db_rel_path and db_rel_path != ":memory:":
                Path(db_rel_path).parent.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

    @contextmanager
    def start_run(self, run_name: str | None = None, tags: dict[str, str] | None = None) -> Iterator[mlflow.ActiveRun]:
        self.configure()
        active_name = run_name or self.run_name
        with mlflow.start_run(run_name=active_name) as run:
            if tags:
                mlflow.set_tags(tags)
            yield run

    def log_config_dict(self, cfg: dict[str, Any]) -> None:
        flat = _flatten_params(cfg)
        safe_params = {k: str(v)[:490] for k, v in flat.items()}
        mlflow.log_params(safe_params)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "resolved_config.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            mlflow.log_artifact(str(cfg_path), artifact_path="config")

    def log_metrics_dict(self, metrics: dict[str, float], step: int | None = None) -> None:
        clean_metrics = {
            _sanitize_metric_name(k): float(v)
            for k, v in metrics.items()
            if v is not None and not isinstance(v, bool)
        }
        mlflow.log_metrics(clean_metrics, step=step)

    def log_epoch_losses(self, losses: list[float], metric_name: str = "two_tower/train_loss") -> None:
        safe_name = _sanitize_metric_name(metric_name)
        for epoch_idx, loss_val in enumerate(losses, start=1):
            mlflow.log_metric(safe_name, float(loss_val), step=epoch_idx)

    def log_model_artifacts(self, lgb_model: Any, catboost_model: Any | None = None) -> None:
        if not self.log_models:
            return
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            lgb_file = tmp_path / "lightgbm_ranker.txt"
            lgb_model.booster_.save_model(str(lgb_file))
            mlflow.log_artifact(str(lgb_file), artifact_path="models/lightgbm")

            if catboost_model is not None:
                cb_file = tmp_path / "catboost_ranker.cbm"
                catboost_model.save_model(str(cb_file))
                mlflow.log_artifact(str(cb_file), artifact_path="models/catboost")