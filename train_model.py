"""Train, calibrate, and evaluate an XGBoost liquidation-risk model."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DATASET_OUTPUT,
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST,
    INSOLVENT_LTV_SENTINEL,
    RANDOM_STATE,
)
from logging_config import configure_logging

LOGGER = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "total_collateral_usd",
    "total_debt_usd",
    "ltv",
    "health_factor",
    "is_insolvent",
    "num_positions",
    "num_lend_positions",
    "num_borrow_positions",
    "num_debt_assets",
    "debt_stable_share",
    "collateral_volatile_share",
    "debt_concentration_hhi",
    "collateral_concentration_hhi",
]
THRESHOLD_CANDIDATES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]
HYPERPARAMETER_GRID = [
    {"max_depth": 3, "learning_rate": 0.10, "n_estimators": 120},
    {"max_depth": 5, "learning_rate": 0.10, "n_estimators": 150},
    {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 200},
]
UNDERSAMPLE_NEG_TO_POS_RATIO = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train an XGBoost model with a temporal split when timestamps exist, "
            "select hyperparameters and the decision threshold on validation "
            "data, then evaluate once on the untouched test set."
        )
    )
    parser.add_argument("--input", default=DEFAULT_DATASET_OUTPUT)
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


class SigmoidCalibrator:
    """Platt scaling on validation scores."""

    def __init__(self) -> None:
        self.coef = 1.0
        self.intercept = 0.0
        self.fitted = False

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> SigmoidCalibrator:
        features = np.asarray(scores, dtype=float).reshape(-1, 1)
        target = np.asarray(labels, dtype=int)
        if len(np.unique(target)) < 2:
            LOGGER.warning("Calibration skipped because validation has one class")
            self.fitted = False
            return self
        model = LogisticRegression(solver="lbfgs")
        model.fit(features, target)
        self.coef = float(model.coef_[0][0])
        self.intercept = float(model.intercept_[0])
        self.fitted = True
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        raw = np.asarray(scores, dtype=float)
        if not self.fitted:
            return raw
        logits = np.clip(self.coef * raw + self.intercept, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def to_dict(self) -> dict[str, Any]:
        if not self.fitted:
            return {"fitted": False}
        return {
            "fitted": True,
            "coef": self.coef,
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SigmoidCalibrator:
        calibrator = cls()
        if not payload.get("fitted"):
            return calibrator
        calibrator.coef = float(payload["coef"])
        calibrator.intercept = float(payload["intercept"])
        calibrator.fitted = True
        return calibrator


def prepare_feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required engineered features. "
            f"Missing columns: {missing}. Re-run feature_engineering.py."
        )
    features = frame[FEATURE_COLUMNS].copy()
    features["ltv"] = features["ltv"].fillna(INSOLVENT_LTV_SENTINEL)
    features["health_factor"] = features["health_factor"].replace([np.inf, -np.inf], np.nan)
    return features


def _has_usable_timestamps(frame: pd.DataFrame) -> bool:
    if "snapshot_timestamp" not in frame.columns:
        return False
    timestamps = pd.to_numeric(frame["snapshot_timestamp"], errors="coerce")
    return bool(timestamps.notna().sum() >= 3 and timestamps.nunique(dropna=True) > 1)


def split_train_val_test(
    frame: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Chronological split when timestamps exist; otherwise stratified fallback."""
    if _has_usable_timestamps(frame):
        ordered = frame.copy()
        ordered["_ts"] = pd.to_numeric(ordered["snapshot_timestamp"], errors="coerce")
        ordered = ordered.sort_values(["_ts", "account_id"], kind="mergesort")
        n_rows = len(ordered)
        train_end = max(1, int(n_rows * 0.70))
        val_end = max(train_end + 1, int(n_rows * 0.85))
        if val_end >= n_rows:
            val_end = n_rows - 1
        train = ordered.iloc[:train_end].drop(columns="_ts")
        valid = ordered.iloc[train_end:val_end].drop(columns="_ts")
        test = ordered.iloc[val_end:].drop(columns="_ts")
        split_name = "temporal"
        if (
            train["is_liquidated"].nunique() < 2
            or valid["is_liquidated"].nunique() < 2
            or test.empty
        ):
            LOGGER.warning("Temporal split lacked class coverage; falling back to stratified split")
        else:
            return train, valid, test, split_name

    train_val, test = train_test_split(
        frame,
        test_size=0.15,
        random_state=random_state,
        stratify=frame["is_liquidated"],
    )
    train, valid = train_test_split(
        train_val,
        test_size=0.1765,
        random_state=random_state,
        stratify=train_val["is_liquidated"],
    )
    return train, valid, test, "stratified"


def build_model(scale_pos_weight: float, params: dict[str, Any]) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        scale_pos_weight=scale_pos_weight,
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        n_estimators=int(params["n_estimators"]),
        random_state=RANDOM_STATE,
        eval_metric="aucpr",
        n_jobs=1,
    )


def undersample_training_set(
    features: pd.DataFrame,
    labels: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    train_df = features.copy()
    train_df["is_liquidated"] = labels.to_numpy()
    positives = train_df[train_df["is_liquidated"] == 1]
    negatives = train_df[train_df["is_liquidated"] == 0]
    if positives.empty:
        raise ValueError("Cannot undersample because there are no positive samples.")
    target_negative_count = min(len(negatives), len(positives) * UNDERSAMPLE_NEG_TO_POS_RATIO)
    sampled_negatives = negatives.sample(n=target_negative_count, random_state=RANDOM_STATE)
    balanced = pd.concat([positives, sampled_negatives]).sample(frac=1.0, random_state=RANDOM_STATE)
    return balanced[FEATURE_COLUMNS], balanced["is_liquidated"]


def business_cost(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    del tn, tp
    return float(fn * FALSE_NEGATIVE_COST + fp * FALSE_POSITIVE_COST)


def select_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    rows = []
    for threshold in THRESHOLD_CANDIDATES:
        y_pred = (y_proba >= threshold).astype(int)
        precision_1 = float(precision_score(y_true, y_pred, zero_division=0))
        recall_1 = float(recall_score(y_true, y_pred, zero_division=0))
        cost = business_cost(y_true, y_pred)
        row = {
            "threshold": threshold,
            "precision": precision_1,
            "recall": recall_1,
            "business_cost": cost,
        }
        rows.append(row)
        if best is None or cost < best["business_cost"]:
            best = row
    assert best is not None
    return {"best": best, "sweep": rows}


def trivial_baseline_costs(y_true: np.ndarray) -> dict[str, float]:
    positives = int(np.sum(y_true == 1))
    negatives = int(np.sum(y_true == 0))
    return {
        "always_negative_cost": float(positives * FALSE_NEGATIVE_COST),
        "always_positive_cost": float(negatives * FALSE_POSITIVE_COST),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = (y_proba >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "business_cost": business_cost(y_true, y_pred),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "classification_report": classification_report(
            y_true, y_pred, zero_division=0, output_dict=True
        ),
        "trivial_baselines": trivial_baseline_costs(y_true),
    }
    return metrics


def save_artifacts(
    artifacts_dir: Path,
    model: xgb.XGBClassifier,
    calibrator: SigmoidCalibrator,
    metadata: dict[str, Any],
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(artifacts_dir / "model.ubj")
    model.save_model(artifacts_dir / "model.json")
    with (artifacts_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (artifacts_dir / "calibration.json").open("w", encoding="utf-8") as handle:
        json.dump(calibrator.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")


def train_xgboost(
    input_path: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    frame = pd.read_csv(input_path)
    if "is_liquidated" not in frame.columns:
        raise ValueError("Dataset is missing is_liquidated")
    features = prepare_feature_matrix(frame)
    labels = frame["is_liquidated"].astype(int)
    modeling = features.copy()
    modeling["is_liquidated"] = labels.to_numpy()
    if "snapshot_timestamp" in frame.columns:
        modeling["snapshot_timestamp"] = frame["snapshot_timestamp"]
    if "account_id" in frame.columns:
        modeling["account_id"] = frame["account_id"]
    else:
        modeling["account_id"] = np.arange(len(modeling))

    train_df, val_df, test_df, split_name = split_train_val_test(modeling)
    LOGGER.info(
        "Split=%s train=%s val=%s test=%s",
        split_name,
        len(train_df),
        len(val_df),
        len(test_df),
    )

    x_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["is_liquidated"]
    x_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["is_liquidated"].to_numpy()
    x_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["is_liquidated"].to_numpy()

    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())
    if positive_count == 0:
        raise ValueError("Training split contains no positive samples (class 1).")
    scale_pos_weight = negative_count / positive_count

    best_candidate: dict[str, Any] | None = None
    for params in HYPERPARAMETER_GRID:
        for strategy in ("scale_pos_weight", "undersample"):
            if strategy == "scale_pos_weight":
                model = build_model(scale_pos_weight, params)
                model.fit(x_train, y_train)
            else:
                x_balanced, y_balanced = undersample_training_set(x_train, y_train)
                model = build_model(1.0, params)
                model.fit(x_balanced, y_balanced)
            val_scores = model.predict_proba(x_val)[:, 1]
            val_pr_auc = float(average_precision_score(y_val, val_scores))
            LOGGER.info(
                "Validation candidate strategy=%s params=%s PR-AUC=%.4f",
                strategy,
                params,
                val_pr_auc,
            )
            if best_candidate is None or val_pr_auc > best_candidate["val_pr_auc"]:
                best_candidate = {
                    "model": model,
                    "params": params,
                    "strategy": strategy,
                    "val_pr_auc": val_pr_auc,
                    "val_scores": val_scores,
                }

    assert best_candidate is not None
    calibrator = SigmoidCalibrator().fit(best_candidate["val_scores"], y_val)
    calibrated_val = calibrator.predict(best_candidate["val_scores"])
    threshold_result = select_threshold(y_val, calibrated_val)
    threshold = float(threshold_result["best"]["threshold"])

    raw_test_scores = best_candidate["model"].predict_proba(x_test)[:, 1]
    calibrated_test = calibrator.predict(raw_test_scores)
    test_metrics = evaluate_predictions(y_test, calibrated_test, threshold)
    LOGGER.info(
        "Test PR-AUC=%.4f cost=%.1f always_negative_cost=%.1f always_positive_cost=%.1f",
        test_metrics["pr_auc"],
        test_metrics["business_cost"],
        test_metrics["trivial_baselines"]["always_negative_cost"],
        test_metrics["trivial_baselines"]["always_positive_cost"],
    )

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "split": split_name,
        "selected_strategy": best_candidate["strategy"],
        "selected_params": best_candidate["params"],
        "validation_pr_auc": best_candidate["val_pr_auc"],
        "threshold": threshold,
        "threshold_sweep_validation": threshold_result["sweep"],
        "test_metrics": test_metrics,
        "scale_pos_weight": scale_pos_weight,
        "notes": (
            "Metrics in this file are produced by the current training run. "
            "Re-extract pre-liquidation snapshots before treating them as "
            "benchmark results."
        ),
    }
    save_artifacts(artifacts_dir, best_candidate["model"], calibrator, metadata)
    return metadata


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    metadata = train_xgboost(Path(args.input), Path(args.artifacts_dir))
    LOGGER.info(
        "Saved model artifacts to %s with threshold %.2f",
        args.artifacts_dir,
        metadata["threshold"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
