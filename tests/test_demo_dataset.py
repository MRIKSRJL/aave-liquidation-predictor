"""Synthetic demo dataset generator tests."""

from __future__ import annotations

from demo_dataset import generate_demo_dataset, resolve_demo_run_seed
from train_model import FEATURE_COLUMNS, split_train_val_test
from ui_helpers import validate_training_frame


def test_demo_dataset_has_required_columns_and_both_classes() -> None:
    frame = generate_demo_dataset(n_rows=120, seed=7)
    for column in [*FEATURE_COLUMNS, "is_liquidated", "snapshot_timestamp", "account_id"]:
        assert column in frame.columns
    assert set(frame["is_liquidated"].unique()) == {0, 1}
    assert validate_training_frame(frame) == []
    assert frame["snapshot_timestamp"].is_monotonic_increasing


def test_demo_dataset_is_deterministic() -> None:
    left = generate_demo_dataset(n_rows=80, seed=11)
    right = generate_demo_dataset(n_rows=80, seed=11)
    assert left.equals(right)


def test_fresh_demo_seed_draws_are_distinct() -> None:
    first = resolve_demo_run_seed(fresh_draw=True, fixed_seed=42)
    second = resolve_demo_run_seed(fresh_draw=True, fixed_seed=42)
    if first == second:
        second = resolve_demo_run_seed(fresh_draw=True, fixed_seed=42)
    assert first != second
    left = generate_demo_dataset(n_rows=80, seed=first)
    right = generate_demo_dataset(n_rows=80, seed=second)
    assert not left.equals(right)


def test_fixed_demo_seed_stays_reproducible() -> None:
    first = resolve_demo_run_seed(fresh_draw=False, fixed_seed=42)
    second = resolve_demo_run_seed(fresh_draw=False, fixed_seed=42)
    assert first == second == 42
    left = generate_demo_dataset(n_rows=80, seed=first)
    right = generate_demo_dataset(n_rows=80, seed=second)
    assert left.equals(right)


def test_demo_dataset_supports_chronological_split() -> None:
    frame = generate_demo_dataset(n_rows=200, seed=3)
    train, valid, test, split_name = split_train_val_test(frame)
    assert split_name == "temporal"
    assert train["snapshot_timestamp"].max() <= valid["snapshot_timestamp"].min()
    assert valid["snapshot_timestamp"].max() <= test["snapshot_timestamp"].min()


def test_liquidated_demo_rows_have_weaker_health_factor() -> None:
    frame = generate_demo_dataset(n_rows=400, seed=42)
    healthy = frame.loc[frame["is_liquidated"] == 0, "health_factor"].median()
    liquidated = frame.loc[frame["is_liquidated"] == 1, "health_factor"].median()
    assert liquidated < healthy
