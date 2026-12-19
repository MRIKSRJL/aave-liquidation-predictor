"""Unit tests for Streamlit UI helpers and scoring utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from demo_dataset import generate_demo_dataset
from pipeline import run_modeling
from train_model import TrainConfig
from ui_helpers import (
    artifacts_available,
    artifacts_zip_bytes,
    build_account_frame,
    dataset_summary,
    default_account_values,
    discover_local_datasets,
    figure_calibration,
    figure_confusion_matrix,
    figure_cost_curve,
    figure_feature_importance,
    figure_precision_recall,
    kpi_cards,
    persist_training_result,
    risk_indicators,
    risk_verdict,
    score_feature_frame,
    validate_training_frame,
)


def test_validate_training_frame_detects_missing_columns() -> None:
    errors = validate_training_frame(pd.DataFrame({"account_id": ["0x1"]}))
    assert errors
    assert "Missing required columns" in errors[0]


def test_dataset_summary_counts_positives() -> None:
    frame = generate_demo_dataset(n_rows=100, seed=1)
    summary = dataset_summary(frame)
    assert summary["rows"] == 100
    assert summary["positives"] == int(frame["is_liquidated"].sum())
    assert summary["has_timestamps"] is True


def test_discover_local_datasets(tmp_path: Path) -> None:
    frame = generate_demo_dataset(n_rows=80, seed=2)
    good = tmp_path / "features.csv"
    bad = tmp_path / "notes.csv"
    frame.to_csv(good, index=False)
    pd.DataFrame({"foo": [1]}).to_csv(bad, index=False)
    found = discover_local_datasets(tmp_path)
    assert found == [good]


def test_single_account_scoring_and_risk_notes(tmp_path: Path) -> None:
    frame = generate_demo_dataset(n_rows=160, seed=5)
    result = run_modeling(
        frame,
        artifacts_dir=tmp_path / "artifacts",
        config=TrainConfig(search_preset="fast", split_strategy="temporal"),
    )
    account = build_account_frame(default_account_values())
    scored = score_feature_frame(
        account,
        result.model,
        result.calibrator,
        float(result.metadata["threshold"]),
    )
    probability = float(scored.iloc[0]["calibrated_probability"])
    assert 0.0 <= probability <= 1.0
    notes = risk_indicators(scored.iloc[0], probability, float(result.metadata["threshold"]))
    assert notes
    assert risk_verdict(0.9, 0.4) == "High risk"
    default_notes = risk_indicators(default_account_values(), 0.037, 0.10)
    assert all("close to liquidation" not in note for note in default_notes)
    cards = kpi_cards(result.metadata)
    assert "pr_auc" in cards and "roc_auc" in cards
    persist_training_result(result, tmp_path / "saved")
    assert artifacts_available(tmp_path / "saved")
    assert artifacts_zip_bytes(tmp_path / "saved")


def test_diagnostic_figures_render() -> None:
    frame = generate_demo_dataset(n_rows=160, seed=9)
    result = run_modeling(
        frame,
        artifacts_dir=None,
        config=TrainConfig(search_preset="fast"),
    )
    figures = [
        figure_precision_recall(result.diagnostics),
        figure_cost_curve(result.diagnostics, float(result.metadata["threshold"])),
        figure_confusion_matrix(result.metadata),
        figure_feature_importance(result.diagnostics),
        figure_calibration(result.diagnostics),
    ]
    for figure in figures:
        assert figure.axes
