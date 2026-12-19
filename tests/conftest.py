"""Shared synthetic fixtures for pipeline tests."""

from __future__ import annotations

from typing import Any


def make_position(
    *,
    position_id: str = "pos-1",
    side: str = "LENDER",
    balance: str = "1000000000000000000",
    symbol: str = "WETH",
    decimals: int = 18,
    price: str = "2000",
    is_collateral: bool | None = True,
    liquidation_threshold: str = "80",
    hash_closed: str | None = None,
    block_closed: str | None = "0",
) -> dict[str, Any]:
    return {
        "id": position_id,
        "side": side,
        "balance": balance,
        "isCollateral": is_collateral,
        "hashClosed": hash_closed,
        "blockNumberClosed": block_closed,
        "asset": {
            "symbol": symbol,
            "decimals": decimals,
            "lastPriceUSD": price,
        },
        "market": {
            "liquidationThreshold": liquidation_threshold,
            "maximumLTV": "75",
            "canUseAsCollateral": True,
            "inputTokenPriceUSD": price,
            "inputToken": {
                "symbol": symbol,
                "decimals": decimals,
                "lastPriceUSD": price,
            },
        },
    }


def make_account(
    account_id: str,
    positions: list[dict[str, Any]],
    *,
    snapshot_block: int = 100,
    snapshot_timestamp: int = 1_700_000_000,
    is_liquidated: int = 0,
) -> dict[str, Any]:
    return {
        "id": account_id,
        "positions": positions,
        "snapshot_block": snapshot_block,
        "snapshot_timestamp": snapshot_timestamp,
        "is_liquidated": is_liquidated,
        "liquidationCount": is_liquidated,
        "openPositionCount": len(positions),
    }
