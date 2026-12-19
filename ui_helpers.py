"""Pure helpers for the Streamlit modeling interface."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from config import DEFAULT_ARTIFACTS_DIR, INSOLVENT_LTV_SENTINEL
from predict import load_artifacts, predict_frame
from train_model import FEATURE_COLUMNS, TrainingResult

TRAINING_COLUMNS = [*FEATURE_COLUMNS, "is_liquidated"]
ACCOUNT_FORM_FIELDS = [
    "total_collateral_usd",
    "total_debt_usd",
    "health_factor",
    "ltv",
    "num_lend_positions",
    "num_borrow_positions",
    "num_debt_assets",
    "debt_stable_share",
    "collateral_volatile_share",
    "debt_concentration_hhi",
    "collateral_concentration_hhi",
]


def validate_training_frame(frame: pd.DataFrame) -> list[str]:
    """Return human-readable problems that would block a modeling run."""
    errors: list[str] = []
    if frame.empty:
        errors.append("The dataset is empty.")
        return errors
    missing = [column for column in TRAINING_COLUMNS if column not in frame.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
        return errors
    labels = pd.to_numeric(frame["is_liquidated"], errors="coerce")
    if labels.isna().any():
        errors.append("is_liquidated contains non-numeric values.")
    unique_labels = set(labels.dropna().astype(int).unique())
    if unique_labels - {0, 1}:
        errors.append("is_liquidated must contain only 0 and 1.")
    if labels.nunique(dropna=True) < 2:
        errors.append("The dataset needs both liquidated and healthy accounts.")
    if len(frame) < 40:
        errors.append("Need at least 40 rows for a train/validation/test split.")
    return errors


def dataset_summary(frame: pd.DataFrame) -> dict[str, Any]:
    labels = frame["is_liquidated"].astype(int) if "is_liquidated" in frame.columns else None
    positives = int(labels.sum()) if labels is not None else 0
    return {
        "rows": int(len(frame)),
        "positives": positives,
        "positive_rate": float(positives / len(frame)) if len(frame) else 0.0,
        "has_timestamps": bool(
            "snapshot_timestamp" in frame.columns
            and pd.to_numeric(frame["snapshot_timestamp"], errors="coerce").notna().any()
        ),
        "columns": list(frame.columns),
    }


def discover_local_datasets(root: Path | None = None) -> list[Path]:
    """Find local CSV files that look like engineered feature tables."""
    search_root = root or Path.cwd()
    candidates: list[Path] = []
    for path in sorted(search_root.glob("*.csv")):
        try:
            preview = pd.read_csv(path, nrows=5)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            continue
        if all(column in preview.columns for column in TRAINING_COLUMNS):
            candidates.append(path)
    return candidates


def artifacts_available(artifacts_dir: Path | None = None) -> bool:
    directory = artifacts_dir or DEFAULT_ARTIFACTS_DIR
    metadata = directory / "metadata.json"
    model = directory / "model.ubj"
    if not model.exists():
        model = directory / "model.json"
    return metadata.exists() and model.exists()


def default_account_values() -> dict[str, float | int]:
    return {
        "total_collateral_usd": 12_500.0,
        "total_debt_usd": 7_800.0,
        "health_factor": 1.18,
        "ltv": 0.62,
        "is_insolvent": 0,
        "num_lend_positions": 2,
        "num_borrow_positions": 1,
        "num_positions": 3,
        "num_debt_assets": 1,
        "debt_stable_share": 0.85,
        "collateral_volatile_share": 0.70,
        "debt_concentration_hhi": 1.0,
        "collateral_concentration_hhi": 0.55,
    }


def build_account_frame(values: dict[str, Any]) -> pd.DataFrame:
    """Turn a single-account form payload into a one-row feature table."""
    collateral = float(values.get("total_collateral_usd") or 0.0)
    debt = float(values.get("total_debt_usd") or 0.0)
    is_insolvent = int(collateral == 0 and debt > 0)
    ltv = values.get("ltv")
    if ltv in (None, "") or pd.isna(ltv):
        ltv = debt / collateral if collateral > 0 else np.nan
    health_factor = values.get("health_factor")
    if health_factor in (None, "") or pd.isna(health_factor):
        health_factor = np.nan
    num_lend = int(values.get("num_lend_positions") or 0)
    num_borrow = int(values.get("num_borrow_positions") or 0)
    row = {
        "account_id": values.get("account_id") or "manual-account",
        "total_collateral_usd": collateral,
        "total_debt_usd": debt,
        "ltv": float(ltv) if not pd.isna(ltv) else np.nan,
        "health_factor": float(health_factor) if not pd.isna(health_factor) else np.nan,
        "is_insolvent": is_insolvent,
        "num_lend_positions": num_lend,
        "num_borrow_positions": num_borrow,
        "num_positions": int(values.get("num_positions") or (num_lend + num_borrow)),
        "num_debt_assets": int(values.get("num_debt_assets") or max(num_borrow, 1)),
        "debt_stable_share": float(values.get("debt_stable_share") or 0.0),
        "collateral_volatile_share": float(values.get("collateral_volatile_share") or 0.0),
        "debt_concentration_hhi": float(values.get("debt_concentration_hhi") or 0.0),
        "collateral_concentration_hhi": float(values.get("collateral_concentration_hhi") or 0.0),
    }
    return pd.DataFrame([row])


def risk_indicators(
    row: pd.Series | dict[str, Any], probability: float, threshold: float
) -> list[str]:
    """Return concise risk notes for a scored account."""
    data = dict(row)
    notes: list[str] = []
    health_factor = data.get("health_factor")
    ltv = data.get("ltv")
    if int(data.get("is_insolvent") or 0) == 1:
        notes.append("Account is insolvent: debt is open with no collateral.")
    if health_factor is not None and not pd.isna(health_factor):
        if float(health_factor) < 1.0:
            notes.append(f"Health Factor {float(health_factor):.2f} is below 1.0.")
        elif float(health_factor) < 1.10:
            notes.append(f"Health Factor {float(health_factor):.2f} has a thin liquidation buffer.")
    if ltv is not None and not pd.isna(ltv) and float(ltv) >= 0.80:
        notes.append(f"LTV {float(ltv):.2f} is elevated.")
    if probability >= threshold:
        notes.append("Calibrated probability is at or above the decision threshold.")
    else:
        notes.append("Calibrated probability is below the decision threshold.")
    return notes


def risk_verdict(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "High risk"
    if probability >= max(0.0, threshold * 0.6):
        return "Watch"
    return "Lower risk"


def score_feature_frame(
    frame: pd.DataFrame,
    model: Any,
    calibrator: Any,
    threshold: float,
) -> pd.DataFrame:
    return predict_frame(frame, model, calibrator, threshold)


def load_scoring_bundle(
    artifacts_dir: Path | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    return load_artifacts(artifacts_dir or DEFAULT_ARTIFACTS_DIR)


def kpi_cards(metadata: dict[str, Any]) -> dict[str, Any]:
    metrics = metadata["test_metrics"]
    baselines = metrics["trivial_baselines"]
    return {
        "pr_auc": float(metrics["pr_auc"]),
        "roc_auc": float(metrics.get("roc_auc", float("nan"))),
        "threshold": float(metadata["threshold"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics.get("f1", 0.0)),
        "business_cost": float(metrics["business_cost"]),
        "always_negative_cost": float(baselines["always_negative_cost"]),
        "always_positive_cost": float(baselines["always_positive_cost"]),
        "split": metadata.get("split", "unknown"),
    }


def predictions_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def artifacts_zip_bytes(artifacts_dir: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("model.ubj", "model.json", "metadata.json", "calibration.json"):
            path = artifacts_dir / name
            if path.exists():
                archive.write(path, arcname=name)
    return buffer.getvalue()


def persist_training_result(result: TrainingResult, artifacts_dir: Path) -> None:
    from train_model import save_artifacts

    save_artifacts(artifacts_dir, result.model, result.calibrator, result.metadata)


def _style_axes(axis: Any, title: str, xlabel: str, ylabel: str) -> None:
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)


def figure_precision_recall(diagnostics: dict[str, Any]) -> Figure:
    curve = diagnostics.get("precision_recall_curve") or {}
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    recall = curve.get("recall") or []
    precision = curve.get("precision") or []
    if recall and precision:
        axis.plot(recall, precision, color="#5b4b8a", linewidth=2)
    _style_axes(axis, "Precision-Recall curve (test)", "Recall", "Precision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.05)
    figure.tight_layout()
    return figure


def figure_cost_curve(diagnostics: dict[str, Any], threshold: float) -> Figure:
    rows = diagnostics.get("validation_cost_curve") or []
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    if rows:
        xs = [row["threshold"] for row in rows]
        ys = [row["business_cost"] for row in rows]
        axis.plot(xs, ys, color="#0f766e", linewidth=2, marker="o")
        axis.axvline(threshold, color="#b45309", linestyle="--", label=f"Selected {threshold:.2f}")
        axis.legend()
    _style_axes(
        axis,
        "Validation business cost vs threshold",
        "Threshold",
        "Business cost",
    )
    figure.tight_layout()
    return figure


def figure_confusion_matrix(metadata: dict[str, Any]) -> Figure:
    matrix = metadata["test_metrics"]["confusion_matrix"]
    values = np.array(
        [[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]],
        dtype=int,
    )
    figure, axis = plt.subplots(figsize=(5.2, 4.2))
    image = axis.imshow(values, cmap="Blues")
    axis.set_xticks([0, 1], labels=["Pred healthy", "Pred liquidated"])
    axis.set_yticks([0, 1], labels=["Actual healthy", "Actual liquidated"])
    for row in range(2):
        for col in range(2):
            axis.text(col, row, str(values[row, col]), ha="center", va="center", color="#111827")
    axis.set_title("Test confusion matrix")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    return figure


def figure_feature_importance(diagnostics: dict[str, Any]) -> Figure:
    rows = list(diagnostics.get("feature_importances") or [])
    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    if rows:
        ordered = list(reversed(rows))
        axis.barh(
            [row["feature"] for row in ordered],
            [row["importance"] for row in ordered],
            color="#1d4ed8",
        )
    _style_axes(axis, "Feature importances", "Importance", "")
    figure.tight_layout()
    return figure


def figure_calibration(diagnostics: dict[str, Any]) -> Figure:
    curve = diagnostics.get("calibration_curve") or {}
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    axis.plot([0, 1], [0, 1], linestyle="--", color="#9ca3af", label="Perfect calibration")
    prob_pred = curve.get("prob_pred") or []
    prob_true = curve.get("prob_true") or []
    if prob_pred and prob_true:
        axis.plot(prob_pred, prob_true, marker="o", color="#be123c", label="Model")
    axis.legend()
    _style_axes(axis, "Calibration curve (test)", "Predicted probability", "Observed frequency")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    figure.tight_layout()
    return figure


def close_figure(figure: Figure) -> None:
    plt.close(figure)


def metadata_json_bytes(metadata: dict[str, Any]) -> bytes:
    return (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")


def fill_scoring_defaults(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure uploaded scoring tables have the engineered feature columns."""
    scored = frame.copy()
    if "ltv" in scored.columns:
        scored["ltv"] = scored["ltv"].fillna(INSOLVENT_LTV_SENTINEL)
    return scored
