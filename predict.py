"""Score accounts with a trained and calibrated liquidation-risk model."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import xgboost as xgb

from config import DEFAULT_ARTIFACTS_DIR, DEFAULT_DATASET_OUTPUT
from logging_config import configure_logging
from train_model import FEATURE_COLUMNS, SigmoidCalibrator, prepare_feature_matrix

LOGGER = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run calibrated inference with saved XGBoost artifacts."
    )
    parser.add_argument("--input", default=DEFAULT_DATASET_OUTPUT)
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def load_artifacts(
    artifacts_dir: Path,
) -> tuple[xgb.XGBClassifier, SigmoidCalibrator, dict]:
    metadata_path = artifacts_dir / "metadata.json"
    calibration_path = artifacts_dir / "calibration.json"
    model_path = artifacts_dir / "model.ubj"
    if not model_path.exists():
        model_path = artifacts_dir / "model.json"
    if not metadata_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            f"Missing model artifacts in {artifacts_dir}. Run train_model.py first."
        )

    model = xgb.XGBClassifier()
    model.load_model(model_path)
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    calibration_payload = {"fitted": False}
    if calibration_path.exists():
        with calibration_path.open("r", encoding="utf-8") as handle:
            calibration_payload = json.load(handle)
    calibrator = SigmoidCalibrator.from_dict(calibration_payload)
    return model, calibrator, metadata


def predict_frame(
    frame: pd.DataFrame,
    model: xgb.XGBClassifier,
    calibrator: SigmoidCalibrator,
    threshold: float,
) -> pd.DataFrame:
    features = prepare_feature_matrix(frame)
    raw_scores = model.predict_proba(features[FEATURE_COLUMNS])[:, 1]
    calibrated = calibrator.predict(raw_scores)
    output = frame.copy()
    output["raw_score"] = raw_scores
    output["calibrated_probability"] = calibrated
    output["predicted_liquidation"] = (calibrated >= threshold).astype(int)
    output["decision_threshold"] = threshold
    return output


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    artifacts_dir = Path(args.artifacts_dir)
    model, calibrator, metadata = load_artifacts(artifacts_dir)
    frame = pd.read_csv(args.input)
    scored = predict_frame(
        frame,
        model,
        calibrator,
        threshold=float(metadata["threshold"]),
    )
    scored.to_csv(args.output, index=False)
    LOGGER.info(
        "Wrote %s predictions to %s using threshold %.2f",
        len(scored),
        args.output,
        float(metadata["threshold"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
