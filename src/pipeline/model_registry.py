from __future__ import annotations

import time

import mlflow
from mlflow.entities.model_registry.model_version_status import ModelVersionStatus
from mlflow.tracking import MlflowClient

from src.config import MlflowConfig
from src.exceptions import PipelineError
from src.logger import get_logger
from src.utils import ensure_directory, ensure_parent_dir

logger = get_logger(__name__)


def ensure_tracking_backend(tracking_uri: str) -> None:
    """Create local directories for supported filesystem-backed tracking URIs."""
    sqlite_prefix = "sqlite:///"
    file_prefix = "file:"
    if tracking_uri.startswith(sqlite_prefix):
        ensure_parent_dir(tracking_uri.removeprefix(sqlite_prefix))
    elif tracking_uri.startswith(file_prefix):
        ensure_directory(tracking_uri.removeprefix(file_prefix))


def configure_mlflow(config: MlflowConfig) -> MlflowClient:
    """Initialize MLflow tracking and ensure the experiment exists."""
    ensure_tracking_backend(config.tracking_uri)
    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_registry_uri(config.tracking_uri)

    artifact_location = ensure_directory(config.artifact_location).resolve().as_uri()
    client = MlflowClient(tracking_uri=config.tracking_uri, registry_uri=config.tracking_uri)

    experiment = client.get_experiment_by_name(config.experiment_name)
    if experiment is None:
        logger.info("Creating MLflow experiment %s", config.experiment_name)
        client.create_experiment(
            name=config.experiment_name,
            artifact_location=artifact_location,
        )

    mlflow.set_experiment(config.experiment_name)
    return client


def wait_for_model_version(
    client: MlflowClient,
    name: str,
    version: str,
    timeout_seconds: int = 30,
) -> None:
    """Wait for model registration to complete."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        model_version = client.get_model_version(name=name, version=version)
        status = ModelVersionStatus.from_string(model_version.status)
        if status == ModelVersionStatus.READY:
            return
        if status == ModelVersionStatus.FAILED_REGISTRATION:
            raise PipelineError(
                f"MLflow failed to register model {name} version {version}."
            )
        time.sleep(1)

    raise PipelineError(
        f"Timed out waiting for model {name} version {version} to become READY."
    )


def register_best_model(
    client: MlflowClient,
    run_id: str,
    artifact_path: str,
    config: MlflowConfig,
    selected_model_name: str,
    selection_metric: str,
    selection_value: float,
) -> dict[str, str]:
    """Register the selected model run in MLflow and tag it as champion."""
    model_uri = f"runs:/{run_id}/{artifact_path}"
    registered = mlflow.register_model(
        model_uri=model_uri,
        name=config.registered_model_name,
    )
    version = str(registered.version)
    wait_for_model_version(client, config.registered_model_name, version)

    client.set_model_version_tag(
        name=config.registered_model_name,
        version=version,
        key="selected_model_name",
        value=selected_model_name,
    )
    client.set_model_version_tag(
        name=config.registered_model_name,
        version=version,
        key="selection_metric",
        value=selection_metric,
    )
    client.set_model_version_tag(
        name=config.registered_model_name,
        version=version,
        key="selection_value",
        value=str(round(selection_value, 6)),
    )

    try:
        client.set_registered_model_alias(
            name=config.registered_model_name,
            alias="champion",
            version=version,
        )
    except Exception as exc:  # pragma: no cover - aliasing can vary by backend
        logger.warning("Unable to set MLflow champion alias: %s", exc)

    return {
        "registered_model_name": config.registered_model_name,
        "model_version": version,
        "model_uri": model_uri,
    }
