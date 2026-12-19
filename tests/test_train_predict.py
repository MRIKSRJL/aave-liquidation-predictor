"""Train/validation/test, calibration, and inference tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from predict import load_artifacts, predict_frame
from train_model import (
    FEATURE_COLUMNS,
    SigmoidCalibrator,
    split_train_val_test,
    train_xgboost,
    trivial_baseline_costs,
)


def _synthetic_dataset(n_rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    timestamps = np.arange(1_700_000_000, 1_700_000_000 + n_rows)
    labels = np.array([1 if i % 7 == 0 else 0 for i in range(n_rows)])
    frame = pd.DataFrame(
        {
            "account_id": [f"0x{i:04x}" for i in range(n_rows)],
            "snapshot_timestamp": timestamps,
            "total_collateral_usd": rng.uniform(500, 5000, n_rows),
            "total_debt_usd": rng.uniform(100, 2000, n_rows),
            "ltv": rng.uniform(0.1, 0.9, n_rows),
            "health_factor": rng.uniform(0.8, 2.5, n_rows),
            "is_insolvent": np.zeros(n_rows, dtype=int),
            "num_positions": rng.integers(1, 6, n_rows),
            "num_lend_positions": rng.integers(1, 4, n_rows),
            "num_borrow_positions": rng.integers(1, 3, n_rows),
            "num_debt_assets": rng.integers(1, 3, n_rows),
            "debt_stable_share": rng.uniform(0, 1, n_rows),
            "collateral_volatile_share": rng.uniform(0, 1, n_rows),
            "debt_concentration_hhi": rng.uniform(0.3, 1, n_rows),
            "collateral_concentration_hhi": rng.uniform(0.3, 1, n_rows),
            "is_liquidated": labels,
        }
    )
    frame.loc[labels == 1, "health_factor"] = rng.uniform(0.4, 0.95, labels.sum())
    frame.loc[labels == 1, "ltv"] = rng.uniform(0.8, 1.2, labels.sum())
    return frame


def test_temporal_split_is_chronological() -> None:
    frame = _synthetic_dataset()
    train, valid, test, split_name = split_train_val_test(frame)
    assert split_name == "temporal"
    assert train["snapshot_timestamp"].max() <= valid["snapshot_timestamp"].min()
    assert valid["snapshot_timestamp"].max() <= test["snapshot_timestamp"].min()
    assert len(train) + len(valid) + len(test) == len(frame)


def test_stratified_fallback_without_timestamps() -> None:
    frame = _synthetic_dataset().drop(columns=["snapshot_timestamp"])
    train, valid, test, split_name = split_train_val_test(frame)
    assert split_name == "stratified"
    assert not train.empty and not valid.empty and not test.empty


def test_training_saves_artifacts_and_reports_trivial_baseline(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.csv"
    artifacts_dir = tmp_path / "artifacts"
    _synthetic_dataset().to_csv(dataset_path, index=False)

    metadata = train_xgboost(dataset_path, artifacts_dir)

    assert (artifacts_dir / "model.ubj").exists()
    assert (artifacts_dir / "model.json").exists()
    assert (artifacts_dir / "metadata.json").exists()
    assert "always_negative_cost" in metadata["test_metrics"]["trivial_baselines"]
    assert metadata["threshold"] in {
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
    }
    assert metadata["feature_columns"] == FEATURE_COLUMNS


def test_inference_uses_saved_threshold(tmp_path: Path) -> None:
    dataset = _synthetic_dataset()
    dataset_path = tmp_path / "dataset.csv"
    artifacts_dir = tmp_path / "artifacts"
    dataset.to_csv(dataset_path, index=False)
    metadata = train_xgboost(dataset_path, artifacts_dir)

    model, calibrator, loaded = load_artifacts(artifacts_dir)
    scored = predict_frame(dataset, model, calibrator, loaded["threshold"])
    assert "calibrated_probability" in scored.columns
    assert set(scored["predicted_liquidation"].unique()).issubset({0, 1})
    assert loaded["threshold"] == metadata["threshold"]


def test_calibrator_roundtrip() -> None:
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    calibrator = SigmoidCalibrator().fit(scores, labels)
    restored = SigmoidCalibrator.from_dict(calibrator.to_dict())
    np.testing.assert_allclose(calibrator.predict(scores), restored.predict(scores))


def test_trivial_baseline_costs() -> None:
    labels = np.array([0, 0, 1, 1, 1])
    costs = trivial_baseline_costs(labels)
    assert costs["always_negative_cost"] == 15
    assert costs["always_positive_cost"] == 2
