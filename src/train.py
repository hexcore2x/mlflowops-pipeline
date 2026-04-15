from __future__ import annotations

import argparse
import json

from src.config import TrainingConfig
from src.logger import configure_logging
from src.pipeline.training import train_and_select_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and register the customer churn model."
    )
    parser.add_argument(
        "--config",
        default="configs/training_config.json",
        help="Path to the training configuration JSON file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig.from_json(args.config)
    configure_logging(config.logging.level)
    summary = train_and_select_model(config)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
