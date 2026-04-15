from __future__ import annotations

from src.pipeline.data_ingestion import extract_model_inputs
from src.pipeline.preprocessing import build_preprocessor
from tests.helpers import build_test_config, sample_training_frame


def test_build_preprocessor_transforms_numeric_and_categorical_features(tmp_path) -> None:
    dataframe = sample_training_frame()
    csv_path = tmp_path / "training.csv"
    dataframe.to_csv(csv_path, index=False)
    config = build_test_config(csv_path, tmp_path)

    features, _ = extract_model_inputs(dataframe, config)
    transformed = build_preprocessor(config).fit_transform(features)

    assert transformed.shape[0] == len(features)
    assert transformed.shape[1] > len(config.data.numeric_features)
