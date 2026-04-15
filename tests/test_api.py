from __future__ import annotations

import joblib
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from app.main import app
from app.service import reset_service_cache
from src.pipeline.data_ingestion import extract_model_inputs
from src.pipeline.preprocessing import build_training_pipeline
from src.utils import write_json
from tests.helpers import build_test_config, sample_training_frame


def test_predict_endpoint_returns_prediction_payload(tmp_path, monkeypatch) -> None:
    dataframe = sample_training_frame()
    csv_path = tmp_path / "training.csv"
    dataframe.to_csv(csv_path, index=False)
    config = build_test_config(csv_path, tmp_path)
    features, target = extract_model_inputs(dataframe, config)

    pipeline = build_training_pipeline(
        config,
        RandomForestClassifier(n_estimators=20, random_state=42),
    )
    pipeline.fit(features, target)
    joblib.dump(pipeline, config.artifacts.model_output_path)
    write_json(
        config.artifacts.metadata_output_path,
        {
            "candidate_model": "random_forest",
            "model_version": "test-version",
            "prediction_threshold": 0.5,
        },
    )

    monkeypatch.setenv("MODEL_ARTIFACT_PATH", str(config.artifacts.model_output_path))
    monkeypatch.setenv("MODEL_METADATA_PATH", str(config.artifacts.metadata_output_path))
    reset_service_cache()

    client = TestClient(app)
    health_response = client.get("/health")
    predict_response = client.post(
        "/predict",
        json={
            "age": 30,
            "tenure_months": 5,
            "monthly_charges": 88.5,
            "contract_type": "Month-to-month",
            "payment_method": "Electronic check",
            "internet_service": "Fiber optic",
            "support_tickets": 4,
            "paperless_billing": "Yes",
        },
    )

    assert health_response.status_code == 200
    assert health_response.json()["status"] == "ok"

    assert predict_response.status_code == 200
    payload = predict_response.json()
    assert 0.0 <= payload["churn_probability"] <= 1.0
    assert payload["predicted_label"] in {"churn", "retain"}
    assert payload["model_name"] == "random_forest"
