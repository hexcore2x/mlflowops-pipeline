from __future__ import annotations

from dataclasses import dataclass, field
from os import getenv
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.schemas import PredictionRequest, PredictionResponse
from src.logger import get_logger
from src.utils import read_json

logger = get_logger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_DIR / "artifacts" / "models" / "churn_model.joblib"
DEFAULT_METADATA_PATH = ROOT_DIR / "artifacts" / "models" / "model_metadata.json"


@dataclass
class PredictionService:
    model_path: Path
    metadata_path: Path
    model: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_environment(cls) -> "PredictionService":
        return cls(
            model_path=Path(getenv("MODEL_ARTIFACT_PATH", DEFAULT_MODEL_PATH)),
            metadata_path=Path(getenv("MODEL_METADATA_PATH", DEFAULT_METADATA_PATH)),
        )

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self.model_path}. Train the model before serving."
            )

        self.model = joblib.load(self.model_path)
        if self.metadata_path.exists():
            self.metadata = read_json(self.metadata_path)
        logger.info("Loaded model artifact from %s", self.model_path)

    def healthcheck(self) -> dict[str, Any]:
        if not self.model_path.exists():
            return {
                "status": "not_ready",
                "model_loaded": False,
                "model_path": str(self.model_path),
            }

        if self.model is None:
            self.load()

        return {
            "status": "ok",
            "model_loaded": True,
            "model_name": self.metadata.get("candidate_model", "unknown"),
            "model_version": self.metadata.get("model_version"),
        }

    def predict(self, payload: PredictionRequest) -> PredictionResponse:
        if self.model is None:
            self.load()

        frame = pd.DataFrame([payload.model_dump()])
        probability = float(self.model.predict_proba(frame)[0, 1])
        threshold = float(self.metadata.get("prediction_threshold", 0.5))
        label = "churn" if probability >= threshold else "retain"

        return PredictionResponse(
            churn_probability=round(probability, 4),
            predicted_label=label,
            model_name=self.metadata.get("candidate_model", "unknown"),
            model_version=self.metadata.get("model_version"),
        )


_prediction_service: PredictionService | None = None


def get_prediction_service(force_reload: bool = False) -> PredictionService:
    global _prediction_service
    if force_reload or _prediction_service is None:
        _prediction_service = PredictionService.from_environment()
    return _prediction_service


def reset_service_cache() -> None:
    global _prediction_service
    _prediction_service = None
