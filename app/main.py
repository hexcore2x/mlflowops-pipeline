from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.schemas import PredictionRequest, PredictionResponse
from app.service import get_prediction_service
from src.logger import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

app = FastAPI(
    title="MLFlowOps Pipeline API",
    description="Inference service for the registered customer churn model.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, object]:
    """Return model readiness status for local orchestration and probes."""
    return get_prediction_service().healthcheck()


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Run online inference for a single customer record."""
    try:
        return get_prediction_service().predict(payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive API guard
        logger.exception("Unexpected prediction failure")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc
