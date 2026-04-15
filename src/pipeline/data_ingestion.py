from __future__ import annotations

import pandas as pd

from src.config import TrainingConfig
from src.exceptions import PipelineError
from src.logger import get_logger
from src.utils import resolve_path

logger = get_logger(__name__)


def validate_raw_dataset(dataframe: pd.DataFrame, config: TrainingConfig) -> None:
    """Validate the raw dataframe before downstream processing."""
    required_columns = set(config.data.all_features + [config.data.target_column])
    missing_columns = required_columns - set(dataframe.columns)
    if missing_columns:
        raise PipelineError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    if dataframe.empty:
        raise PipelineError("Dataset is empty.")

    if dataframe[config.data.target_column].isna().any():
        raise PipelineError("Target column contains missing values.")

    target_values = set(dataframe[config.data.target_column].unique())
    if not target_values.issubset({0, 1}):
        raise PipelineError(
            f"Target column must be binary with values 0/1. Found: {sorted(target_values)}"
        )


def load_raw_dataset(config: TrainingConfig) -> pd.DataFrame:
    """Load the raw dataset from the configured path."""
    dataset_path = resolve_path(config.data.dataset_path)
    if not dataset_path.exists():
        raise PipelineError(f"Dataset not found at {dataset_path}")

    logger.info("Loading dataset from %s", dataset_path)
    dataframe = pd.read_csv(dataset_path)
    validate_raw_dataset(dataframe, config)

    duplicate_count = int(dataframe.duplicated().sum())
    if duplicate_count:
        logger.warning("Dropping %s duplicate rows from the raw dataset", duplicate_count)
        dataframe = dataframe.drop_duplicates().reset_index(drop=True)

    logger.info(
        "Loaded %s rows with %s columns from raw input",
        len(dataframe),
        len(dataframe.columns),
    )
    return dataframe


def extract_model_inputs(
    dataframe: pd.DataFrame, config: TrainingConfig
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features from the target while keeping raw columns intact."""
    features = dataframe[config.data.all_features].copy()
    target = dataframe[config.data.target_column].astype(int).copy()

    for column in config.data.numeric_features:
        features[column] = features[column].astype(float)

    for column in config.data.categorical_features:
        features[column] = features[column].astype(object)

    return features, target
