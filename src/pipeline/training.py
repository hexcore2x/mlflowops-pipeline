from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.config import TrainingConfig
from src.exceptions import PipelineError
from src.logger import get_logger
from src.pipeline.data_ingestion import extract_model_inputs, load_raw_dataset
from src.pipeline.evaluation import evaluate_classifier, is_better_candidate
from src.pipeline.model_registry import configure_mlflow, register_best_model
from src.pipeline.preprocessing import build_training_pipeline
from src.utils import ensure_parent_dir, write_json

logger = get_logger(__name__)


@dataclass
class CandidateResult:
    model_name: str
    pipeline: object
    metrics: dict[str, float]
    report: dict
    run_id: str


def build_candidate_estimators(config: TrainingConfig) -> dict[str, object]:
    """Instantiate supported candidate models from configuration."""
    candidates: dict[str, object] = {}
    for name, params in config.model.candidates.items():
        if name == "logistic_regression":
            candidates[name] = LogisticRegression(**params)
        elif name == "random_forest":
            candidates[name] = RandomForestClassifier(**params)
        else:
            raise PipelineError(f"Unsupported candidate model: {name}")
    return candidates


def train_and_select_model(config: TrainingConfig) -> dict[str, object]:
    """Run end-to-end training, evaluation, tracking, and artifact persistence."""
    client = configure_mlflow(config.mlflow)
    dataframe = load_raw_dataset(config)
    features, target = extract_model_inputs(dataframe, config)

    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=config.split.test_size,
        random_state=config.split.random_state,
        stratify=target if config.split.stratify else None,
    )

    candidate_estimators = build_candidate_estimators(config)
    best_result: CandidateResult | None = None
    candidate_summaries: dict[str, dict[str, object]] = {}

    with mlflow.start_run(run_name="customer-churn-model-selection") as parent_run:
        mlflow.set_tags(
            {
                "pipeline_stage": "training",
                "problem_type": "binary_classification",
                "target_column": config.data.target_column,
            }
        )
        mlflow.log_params(
            {
                "dataset_path": str(config.data.dataset_path),
                "test_size": config.split.test_size,
                "random_state": config.split.random_state,
                "selection_metric": config.model.selection_metric,
                "feature_count": len(config.data.all_features),
            }
        )
        mlflow.log_dict(
            {
                "numeric_features": config.data.numeric_features,
                "categorical_features": config.data.categorical_features,
            },
            "feature_schema.json",
        )

        for model_name, estimator in candidate_estimators.items():
            logger.info("Training candidate model: %s", model_name)
            with mlflow.start_run(run_name=model_name, nested=True) as child_run:
                pipeline = build_training_pipeline(config, estimator)
                pipeline.fit(train_features, train_target)

                metrics, report = evaluate_classifier(pipeline, test_features, test_target)
                signature = infer_signature(
                    train_features.head(5),
                    pipeline.predict_proba(train_features.head(5))[:, 1],
                )

                mlflow.log_params(
                    {
                        "candidate_model": model_name,
                        **{
                            f"model_param_{key}": str(value)
                            for key, value in estimator.get_params().items()
                        },
                    }
                )
                mlflow.log_metrics(metrics)
                mlflow.log_dict(report, f"{model_name}_classification_report.json")
                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    artifact_path="model",
                    signature=signature,
                    input_example=train_features.head(5),
                )

                candidate_result = CandidateResult(
                    model_name=model_name,
                    pipeline=pipeline,
                    metrics=metrics,
                    report=report,
                    run_id=child_run.info.run_id,
                )
                candidate_summaries[model_name] = {
                    "run_id": child_run.info.run_id,
                    "metrics": metrics,
                }

                if is_better_candidate(
                    candidate_metrics=metrics,
                    best_metrics=best_result.metrics if best_result else None,
                    selection_metric=config.model.selection_metric,
                ):
                    best_result = candidate_result

        if best_result is None:
            raise PipelineError("No candidate model completed successfully.")

        model_output_path = ensure_parent_dir(config.artifacts.model_output_path)
        joblib.dump(best_result.pipeline, model_output_path)

        selection_summary = {
            "selected_model": best_result.model_name,
            "selection_metric": config.model.selection_metric,
            "selected_metrics": best_result.metrics,
            "candidate_runs": candidate_summaries,
            "training_run_id": parent_run.info.run_id,
        }
        mlflow.log_params({"selected_model": best_result.model_name})
        mlflow.log_metrics(
            {
                f"selected_{metric_name}": metric_value
                for metric_name, metric_value in best_result.metrics.items()
            }
        )
        mlflow.log_dict(selection_summary, "model_selection_summary.json")

    registration_info = {
        "registered_model_name": None,
        "model_version": None,
        "model_uri": None,
    }
    if config.mlflow.register_model:
        registration_info = register_best_model(
            client=client,
            run_id=best_result.run_id,
            artifact_path="model",
            config=config.mlflow,
            selected_model_name=best_result.model_name,
            selection_metric=config.model.selection_metric,
            selection_value=best_result.metrics[config.model.selection_metric],
        )

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_model": best_result.model_name,
        "prediction_threshold": config.api.prediction_threshold,
        "feature_order": config.data.all_features,
        "target_column": config.data.target_column,
        "run_id": best_result.run_id,
        **registration_info,
    }
    write_json(config.artifacts.metadata_output_path, metadata)
    write_json(config.artifacts.metrics_output_path, selection_summary)

    logger.info(
        "Selected %s with %s=%.4f",
        best_result.model_name,
        config.model.selection_metric,
        best_result.metrics[config.model.selection_metric],
    )

    return {
        "selected_model": best_result.model_name,
        "metrics": best_result.metrics,
        "model_artifact_path": str(model_output_path),
        "metadata_path": str(config.artifacts.metadata_output_path),
        "registered_model_name": registration_info["registered_model_name"],
        "model_version": registration_info["model_version"],
    }
