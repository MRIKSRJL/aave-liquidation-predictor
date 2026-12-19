"""Orchestration tests for modeling helpers and the live pipeline wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from demo_dataset import generate_demo_dataset
from pipeline import run_live_pipeline, run_modeling
from train_model import TrainConfig, train_xgboost


def test_run_modeling_returns_diagnostics_without_writing_when_requested() -> None:
    frame = generate_demo_dataset(n_rows=140, seed=4)
    result = run_modeling(
        frame,
        artifacts_dir=None,
        config=TrainConfig(search_preset="fast", calibrate=True),
    )
    assert result.metadata["threshold"] in {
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
    assert "precision_recall_curve" in result.diagnostics
    assert "feature_importances" in result.diagnostics
    assert not result.test_predictions.empty
    assert "roc_auc" in result.metadata["test_metrics"]
    assert "f1" in result.metadata["test_metrics"]


def test_cli_train_xgboost_still_returns_metadata(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.csv"
    generate_demo_dataset(n_rows=120, seed=8).to_csv(dataset_path, index=False)
    metadata = train_xgboost(dataset_path, tmp_path / "artifacts")
    assert (tmp_path / "artifacts" / "model.ubj").exists()
    assert metadata["feature_columns"]
    assert "train_config" in metadata


def test_custom_costs_and_stratified_split(tmp_path: Path) -> None:
    frame = generate_demo_dataset(n_rows=150, seed=6)
    result = run_modeling(
        frame,
        artifacts_dir=tmp_path / "artifacts",
        config=TrainConfig(
            split_strategy="stratified",
            search_preset="fast",
            false_negative_cost=8.0,
            false_positive_cost=1.0,
            calibrate=False,
            random_state=7,
        ),
    )
    assert result.metadata["split"] == "stratified"
    assert result.metadata["train_config"]["calibrate"] is False
    assert result.calibrator.fitted is False


def test_live_pipeline_uses_extract_and_feature_functions(tmp_path: Path, monkeypatch: Any) -> None:
    healthy_path = tmp_path / "healthy.jsonl"
    liquidated_path = tmp_path / "liquidated.jsonl"
    dataset_path = tmp_path / "dataset.csv"
    progress: list[dict[str, Any]] = []

    class DummyClient:
        def preflight(self) -> dict[str, Any]:
            return {"block": {"number": 1}}

        def close(self) -> None:
            return None

    def fake_healthy(**kwargs: Any) -> int:
        Path(kwargs["output_path"]).write_text("{}\n", encoding="utf-8")
        callback = kwargs.get("progress_callback")
        if callback:
            callback({"stage": "healthy", "pages_this_run": 1, "total_written": 1})
        return 1

    def fake_liquidated(**kwargs: Any) -> int:
        Path(kwargs["output_path"]).write_text("{}\n", encoding="utf-8")
        return 1

    def fake_build_dataset(
        healthy: Path, liquidated: Path, price_source: str = "subgraph"
    ) -> pd.DataFrame:
        del healthy, liquidated, price_source
        return generate_demo_dataset(n_rows=40, seed=1)

    monkeypatch.setattr("pipeline.extract_healthy_accounts", fake_healthy)
    monkeypatch.setattr("pipeline.extract_liquidated_accounts", fake_liquidated)
    monkeypatch.setattr("pipeline.build_dataset", fake_build_dataset)

    dataset = run_live_pipeline(
        healthy_output=healthy_path,
        liquidated_output=liquidated_path,
        dataset_output=dataset_path,
        checkpoint_dir=tmp_path / "ckpt",
        client=DummyClient(),  # type: ignore[arg-type]
        progress_callback=progress.append,
    )
    assert dataset_path.exists()
    assert len(dataset) == 40
    assert any(item.get("stage") == "preflight" for item in progress)
    assert any(item.get("stage") == "features" and item.get("done") for item in progress)
