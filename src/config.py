from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.utils import resolve_path


class DataConfig(BaseModel):
    dataset_path: Path
    target_column: str
    numeric_features: list[str]
    categorical_features: list[str]

    @property
    def all_features(self) -> list[str]:
        return self.numeric_features + self.categorical_features


class SplitConfig(BaseModel):
    test_size: float = Field(default=0.25, gt=0, lt=0.5)
    random_state: int = 42
    stratify: bool = True


class ModelConfig(BaseModel):
    selection_metric: str = "roc_auc"
    candidates: dict[str, dict[str, Any]]


class MlflowConfig(BaseModel):
    tracking_uri: str
    experiment_name: str
    registered_model_name: str
    artifact_location: Path
    register_model: bool = True


class ArtifactConfig(BaseModel):
    model_output_path: Path
    metadata_output_path: Path
    metrics_output_path: Path


class ApiConfig(BaseModel):
    prediction_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class LoggingConfig(BaseModel):
    level: str = "INFO"


class TrainingConfig(BaseModel):
    data: DataConfig
    split: SplitConfig
    model: ModelConfig
    mlflow: MlflowConfig
    artifacts: ArtifactConfig
    api: ApiConfig
    logging: LoggingConfig

    @classmethod
    def from_json(cls, path_like: str | Path) -> "TrainingConfig":
        path = resolve_path(path_like)
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
