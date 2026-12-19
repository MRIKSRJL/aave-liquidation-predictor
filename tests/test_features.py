"""Feature engineering tests for HF, LTV, filtering, and token coverage."""

from __future__ import annotations

import json
import math
from pathlib import Path

from feature_engineering import (
    build_dataset,
    parse_positions_in_usd,
    should_include_account,
)
from prices import FALLBACK_PRICES_USD, TOKEN_MAP
from tests.conftest import make_account, make_position


def test_closed_positions_are_ignored() -> None:
    metrics = parse_positions_in_usd(
        [
            make_position(side="BORROWER", symbol="USDC", decimals=6, price="1"),
            make_position(
                position_id="closed",
                side="BORROWER",
                symbol="DAI",
                balance="0",
                hash_closed="0xclosed",
                block_closed="99",
            ),
        ]
    )
    assert metrics["num_borrow_positions"] == 1
    assert metrics["num_debt_assets"] == 1


def test_health_factor_uses_liquidation_threshold() -> None:
    metrics = parse_positions_in_usd(
        [
            make_position(
                side="LENDER",
                symbol="WETH",
                balance="1000000000000000000",
                price="2000",
                liquidation_threshold="80",
            ),
            make_position(
                position_id="debt",
                side="BORROWER",
                symbol="USDC",
                decimals=6,
                balance="1000000000",
                price="1",
            ),
        ]
    )
    assert metrics["total_collateral_usd"] == 2000
    assert metrics["total_debt_usd"] == 1000
    assert metrics["health_factor"] == 1.6
    assert metrics["ltv"] == 0.5


def test_insolvent_ltv_is_not_masked_as_zero() -> None:
    metrics = parse_positions_in_usd(
        [
            make_position(
                side="BORROWER",
                symbol="USDC",
                decimals=6,
                balance="250000000",
                price="1",
            )
        ]
    )
    assert metrics["is_insolvent"] == 1
    assert math.isnan(metrics["ltv"])
    assert metrics["ltv"] != 0


def test_non_collateral_lender_positions_do_not_back_health_factor() -> None:
    metrics = parse_positions_in_usd(
        [
            make_position(side="LENDER", is_collateral=False, price="2000"),
            make_position(
                position_id="debt",
                side="BORROWER",
                symbol="USDC",
                decimals=6,
                balance="100000000",
                price="1",
            ),
        ]
    )
    assert metrics["total_collateral_usd"] == 0
    assert metrics["is_insolvent"] == 1


def test_inclusion_criteria_are_symmetric() -> None:
    zero_debt = parse_positions_in_usd([make_position(side="LENDER")])
    with_debt = parse_positions_in_usd(
        [
            make_position(side="LENDER"),
            make_position(
                position_id="debt",
                side="BORROWER",
                symbol="USDC",
                decimals=6,
                balance="1000000",
                price="1",
            ),
        ]
    )
    assert should_include_account(zero_debt) is False
    assert should_include_account(with_debt) is True


def test_token_map_and_fallback_cover_polygon_assets() -> None:
    for symbol in ("wstETH", "stMATIC", "MaticX", "POL", "WPOL", "LINK", "CRV", "BAL"):
        assert symbol in TOKEN_MAP
    for coin_id in ("chainlink", "curve-dao-token", "balancer", "wrapped-steth"):
        assert coin_id in FALLBACK_PRICES_USD


def test_build_dataset_prefers_pre_liquidation_rows(tmp_path: Path) -> None:
    healthy_path = tmp_path / "healthy.jsonl"
    liquidated_path = tmp_path / "liquidated.jsonl"
    healthy_account = make_account(
        "0xabc",
        [
            make_position(side="LENDER"),
            make_position(
                position_id="debt",
                side="BORROWER",
                symbol="USDC",
                decimals=6,
                balance="100000000",
                price="1",
            ),
        ],
        snapshot_timestamp=100,
    )
    liquidated_account = make_account(
        "0xabc",
        [
            make_position(side="LENDER", price="1500"),
            make_position(
                position_id="debt",
                side="BORROWER",
                symbol="USDC",
                decimals=6,
                balance="900000000",
                price="1",
            ),
        ],
        snapshot_block=90,
        snapshot_timestamp=90,
        is_liquidated=1,
    )
    healthy_path.write_text(json.dumps(healthy_account) + "\n", encoding="utf-8")
    liquidated_path.write_text(json.dumps(liquidated_account) + "\n", encoding="utf-8")

    dataset = build_dataset(healthy_path, liquidated_path, price_source="subgraph")
    assert len(dataset) == 1
    assert int(dataset.iloc[0]["is_liquidated"]) == 1
    assert int(dataset.iloc[0]["snapshot_block"]) == 90
