from __future__ import annotations

import json

from src.pipeline.training import train_and_select_model
from tests.helpers import build_test_config, sample_training_frame


def test_train_and_select_model_persists_artifacts(tmp_path) -> None:
    dataframe = sample_training_frame()
    csv_path = tmp_path / "training.csv"
    dataframe.to_csv(csv_path, index=False)
    config = build_test_config(csv_path, tmp_path, register_model=False)

    summary = train_and_select_model(config)

    assert summary["selected_model"] in {"logistic_regression", "random_forest"}
    assert config.artifacts.model_output_path.exists()
    assert config.artifacts.metadata_output_path.exists()
    assert config.artifacts.metrics_output_path.exists()
    assert (tmp_path / "mlflow.db").exists()

    metrics_summary = json.loads(config.artifacts.metrics_output_path.read_text())
    assert metrics_summary["selected_model"] == summary["selected_model"]
    assert "candidate_runs" in metrics_summary
