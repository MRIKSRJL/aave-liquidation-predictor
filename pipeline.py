"""High-level orchestration helpers for extraction, features, and training."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_DATASET_OUTPUT,
    DEFAULT_HEALTHY_OUTPUT,
    DEFAULT_LIQUIDATED_OUTPUT,
    DEFAULT_PAGE_SIZE,
)
from extract import extract_healthy_accounts
from extract_liquidated import extract_liquidated_accounts
from feature_engineering import build_dataset
from graph_client import GraphClient
from train_model import TrainConfig, TrainingResult, train_from_frame

LOGGER = logging.getLogger(__name__)
ProgressCallback = Callable[[dict[str, Any]], None]


def run_live_pipeline(
    *,
    api_key: str | None = None,
    healthy_output: Path | str = DEFAULT_HEALTHY_OUTPUT,
    liquidated_output: Path | str = DEFAULT_LIQUIDATED_OUTPUT,
    dataset_output: Path | str = DEFAULT_DATASET_OUTPUT,
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int | None = 5,
    snapshot_block: int | None = None,
    resume: bool = True,
    overwrite: bool = False,
    keep_all_events: bool = False,
    price_source: str = "subgraph",
    progress_callback: ProgressCallback | None = None,
    client: GraphClient | None = None,
) -> pd.DataFrame:
    """Extract snapshots, engineer features, and write the modeling CSV."""
    healthy_path = Path(healthy_output)
    liquidated_path = Path(liquidated_output)
    dataset_path = Path(dataset_output)
    checkpoint_path = Path(checkpoint_dir)

    def _notify(payload: dict[str, Any]) -> None:
        if progress_callback is not None:
            progress_callback(payload)

    owns_client = client is None
    graph_client = client or GraphClient(api_key=api_key)
    try:
        _notify({"stage": "preflight", "message": "Checking The Graph credentials"})
        graph_client.preflight()
        _notify({"stage": "healthy", "message": "Extracting healthy account snapshots"})
        healthy_written = extract_healthy_accounts(
            client=graph_client,
            output_path=healthy_path,
            checkpoint_dir=checkpoint_path,
            page_size=page_size,
            max_pages=max_pages,
            snapshot_block=snapshot_block,
            resume=resume,
            overwrite=overwrite,
            progress_callback=progress_callback,
        )
        _notify({"stage": "liquidated", "message": "Extracting pre-liquidation snapshots"})
        liquidated_written = extract_liquidated_accounts(
            client=graph_client,
            output_path=liquidated_path,
            checkpoint_dir=checkpoint_path,
            page_size=page_size,
            max_pages=max_pages,
            resume=resume,
            overwrite=overwrite,
            keep_all_events=keep_all_events,
            progress_callback=progress_callback,
        )
    finally:
        if owns_client:
            graph_client.close()

    _notify({"stage": "features", "message": "Building the feature dataset"})
    dataset = build_dataset(healthy_path, liquidated_path, price_source=price_source)
    dataset.to_csv(dataset_path, index=False)
    LOGGER.info(
        "Live pipeline wrote %s feature rows to %s (healthy_new=%s, liquidated_new=%s)",
        len(dataset),
        dataset_path,
        healthy_written,
        liquidated_written,
    )
    _notify(
        {
            "stage": "features",
            "done": True,
            "rows": int(len(dataset)),
            "positives": int(dataset["is_liquidated"].sum()) if not dataset.empty else 0,
            "dataset_output": str(dataset_path),
        }
    )
    return dataset


def run_modeling(
    frame: pd.DataFrame,
    *,
    artifacts_dir: Path | str | None = DEFAULT_ARTIFACTS_DIR,
    config: TrainConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> TrainingResult:
    """Train, calibrate, and evaluate a model from a feature table."""
    resolved_dir = None if artifacts_dir is None else Path(artifacts_dir)
    return train_from_frame(
        frame,
        artifacts_dir=resolved_dir,
        config=config,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )
