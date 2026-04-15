from __future__ import annotations

from typing import Any

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(
    model: object, features: Any, target: Any
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute reusable classification metrics for a fitted model."""
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
    }

    report = classification_report(target, predictions, output_dict=True, zero_division=0)
    return metrics, report


def is_better_candidate(
    candidate_metrics: dict[str, float],
    best_metrics: dict[str, float] | None,
    selection_metric: str,
) -> bool:
    """Compare a candidate against the current best result."""
    if best_metrics is None:
        return True

    candidate_score = candidate_metrics[selection_metric]
    best_score = best_metrics[selection_metric]

    if candidate_score > best_score:
        return True

    if candidate_score == best_score:
        return candidate_metrics["f1"] > best_metrics["f1"]

    return False
