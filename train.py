"""Train a model and print its scores.

    python train.py                 trains ACTIVE_MODEL from config.py
    python train.py --model NAME    trains another file in models/
"""
import argparse

import config
from core.data import load_readings
from core.metrics import score_table
from core.training import save_path, train_and_save
from models import get_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a model and print its scores.")
    parser.add_argument("--model", default=config.ACTIVE_MODEL)
    args = parser.parse_args()

    readings = load_readings(config.DATA_PATH)
    bundle = train_and_save(get_model(args.model), readings)
    print(f"Saved {save_path(args.model, config.ARTIFACT_DIR)}\n")
    for row in score_table(bundle["model"], readings):
        print(f"{row['name']:<32} R2 {row['R2']:6.3f}   RMSE {row['RMSE']:6.1f}   MAE {row['MAE']:5.1f}   ({row['period']})")


if __name__ == "__main__":
    main()
