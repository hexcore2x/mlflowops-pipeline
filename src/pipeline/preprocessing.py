from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import TrainingConfig


def build_preprocessor(config: TrainingConfig) -> ColumnTransformer:
    """Create a reusable preprocessing graph for training and inference."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, config.data.numeric_features),
            ("categorical", categorical_pipeline, config.data.categorical_features),
        ]
    )


def build_training_pipeline(config: TrainingConfig, estimator: object) -> Pipeline:
    """Compose preprocessing and model training into one serializable pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(config)),
            ("estimator", estimator),
        ]
    )
