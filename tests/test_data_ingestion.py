from __future__ import annotations

import pandas as pd
import pytest

from src.exceptions import PipelineError
from src.pipeline.data_ingestion import extract_model_inputs, load_raw_dataset
from tests.helpers import build_test_config, sample_training_frame


def test_load_raw_dataset_reads_valid_csv(tmp_path) -> None:
    dataframe = sample_training_frame()
    csv_path = tmp_path / "training.csv"
    dataframe.to_csv(csv_path, index=False)

    config = build_test_config(csv_path, tmp_path)
    loaded = load_raw_dataset(config)
    features, target = extract_model_inputs(loaded, config)

    assert not loaded.empty
    assert list(features.columns) == config.data.all_features
    assert set(target.unique()) == {0, 1}


def test_load_raw_dataset_rejects_missing_required_columns(tmp_path) -> None:
    dataframe = pd.DataFrame(
        [
            {
                "age": 30,
                "tenure_months": 6,
                "monthly_charges": 75.0,
                "support_tickets": 2,
                "paperless_billing": "Yes",
                "churn": 1,
            }
        ]
    )
    csv_path = tmp_path / "bad_training.csv"
    dataframe.to_csv(csv_path, index=False)

    config = build_test_config(csv_path, tmp_path)
    with pytest.raises(PipelineError):
        load_raw_dataset(config)
