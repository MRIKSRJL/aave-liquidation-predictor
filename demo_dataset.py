"""Synthetic Aave-style feature table for offline modeling demos."""

from __future__ import annotations

import secrets

import numpy as np
import pandas as pd

DEMO_DEFAULT_ROWS = 800
DEMO_DEFAULT_SEED = 42
DEMO_POSITIVE_RATE = 0.08
DEMO_START_TIMESTAMP = 1_700_000_000
DEMO_SECONDS_BETWEEN_ROWS = 3_600
DEMO_SEED_MAX = 2_147_483_647


def draw_fresh_demo_seed() -> int:
    """Return a new non-negative seed suitable for NumPy and model training."""
    return secrets.randbelow(DEMO_SEED_MAX) + 1


def resolve_demo_run_seed(*, fresh_draw: bool, fixed_seed: int) -> int:
    """Pick a demo/training seed for one modeling run.

    ``fresh_draw`` draws a new seed so consecutive demo clicks produce distinct
    synthetic datasets. Otherwise the caller-supplied seed is reused.
    """
    if fresh_draw:
        return draw_fresh_demo_seed()
    seed = int(fixed_seed)
    if seed < 0:
        raise ValueError("Le seed doit être un entier positif ou nul.")
    return seed


def generate_demo_dataset(
    n_rows: int = DEMO_DEFAULT_ROWS,
    seed: int = DEMO_DEFAULT_SEED,
    positive_rate: float = DEMO_POSITIVE_RATE,
) -> pd.DataFrame:
    """Build a realistic borrower snapshot table with timestamps and labels.

    The generator does not call The Graph. Liquidation labels are correlated
    with low Health Factor, high LTV, and weaker collateral coverage so a
    modeling run produces usable diagnostics without a live API key.
    """
    if n_rows < 40:
        raise ValueError("Demo dataset needs at least 40 rows for a train/val/test split")
    if not 0.02 <= positive_rate <= 0.40:
        raise ValueError("positive_rate must be between 0.02 and 0.40")

    rng = np.random.default_rng(seed)
    n_positive = max(8, int(round(n_rows * positive_rate)))
    n_positive = min(n_positive, n_rows - 16)
    labels = np.zeros(n_rows, dtype=int)
    positive_index = rng.choice(n_rows, size=n_positive, replace=False)
    labels[positive_index] = 1

    timestamps = DEMO_START_TIMESTAMP + np.arange(n_rows) * DEMO_SECONDS_BETWEEN_ROWS
    blocks = 50_000_000 + np.arange(n_rows) * 12

    collateral = rng.lognormal(mean=8.4, sigma=0.85, size=n_rows)
    ltv = np.clip(rng.normal(0.48, 0.16, size=n_rows), 0.05, 0.95)
    health_factor = np.clip(rng.normal(1.85, 0.45, size=n_rows), 1.05, 4.5)

    ltv[labels == 1] = np.clip(rng.normal(0.92, 0.12, size=n_positive), 0.70, 1.45)
    health_factor[labels == 1] = np.clip(rng.normal(0.82, 0.16, size=n_positive), 0.25, 1.08)
    collateral[labels == 1] *= rng.uniform(0.45, 0.90, size=n_positive)

    insolvent_mask = (labels == 1) & (rng.random(n_rows) < 0.08)
    debt = collateral * ltv
    debt[insolvent_mask] = rng.uniform(200, 2500, size=int(insolvent_mask.sum()))
    collateral[insolvent_mask] = 0.0
    ltv[insolvent_mask] = np.nan
    health_factor[insolvent_mask] = 0.0

    num_lend = rng.integers(1, 5, size=n_rows)
    num_borrow = rng.integers(1, 4, size=n_rows)
    num_debt_assets = np.minimum(num_borrow, rng.integers(1, 4, size=n_rows))
    debt_stable_share = np.clip(rng.beta(2.2, 2.0, size=n_rows), 0.0, 1.0)
    collateral_volatile_share = np.clip(rng.beta(2.4, 1.8, size=n_rows), 0.0, 1.0)
    debt_hhi = np.clip(1.0 / num_debt_assets + rng.normal(0.0, 0.05, size=n_rows), 0.25, 1.0)
    collateral_hhi = np.clip(1.0 / num_lend + rng.normal(0.0, 0.05, size=n_rows), 0.25, 1.0)

    # Healthy accounts keep some high-LTV noise; liquidated accounts keep some
    # recovered Health Factor so the demo is not perfectly separable.
    flip_healthy = (labels == 0) & (rng.random(n_rows) < 0.04)
    health_factor[flip_healthy] = rng.uniform(0.95, 1.15, size=int(flip_healthy.sum()))
    ltv[flip_healthy] = rng.uniform(0.75, 0.95, size=int(flip_healthy.sum()))
    debt[flip_healthy] = collateral[flip_healthy] * ltv[flip_healthy]

    frame = pd.DataFrame(
        {
            "account_id": [f"0xdemo{index:08x}" for index in range(n_rows)],
            "sample_id": [f"demo-{index:08d}" for index in range(n_rows)],
            "snapshot_block": blocks.astype(int),
            "snapshot_timestamp": timestamps.astype(int),
            "total_collateral_usd": np.round(collateral, 4),
            "total_debt_usd": np.round(np.maximum(debt, 1.0), 4),
            "ltv": ltv,
            "health_factor": health_factor,
            "is_insolvent": insolvent_mask.astype(int),
            "num_positions": (num_lend + num_borrow).astype(int),
            "num_lend_positions": num_lend.astype(int),
            "num_borrow_positions": num_borrow.astype(int),
            "num_debt_assets": num_debt_assets.astype(int),
            "debt_stable_share": np.round(debt_stable_share, 6),
            "collateral_volatile_share": np.round(collateral_volatile_share, 6),
            "debt_concentration_hhi": np.round(debt_hhi, 6),
            "collateral_concentration_hhi": np.round(collateral_hhi, 6),
            "is_liquidated": labels,
        }
    )
    return frame
