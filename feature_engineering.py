"""Build time-aligned liquidation-risk features from extracted snapshots."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd

from config import DEFAULT_DATASET_OUTPUT, DEFAULT_HEALTHY_OUTPUT, DEFAULT_LIQUIDATED_OUTPUT
from logging_config import configure_logging
from prices import (
    STABLE_SYMBOLS,
    VOLATILE_SYMBOLS,
    fetch_historical_prices,
    fetch_live_prices,
    resolve_token_price_usd,
)

LOGGER = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Engineer USD risk features from extracted snapshots. Subgraph "
            "prices stored on each position are preferred so historical states "
            "are not valued with today's spot prices."
        )
    )
    parser.add_argument("--healthy", default=DEFAULT_HEALTHY_OUTPUT)
    parser.add_argument("--liquidated", default=DEFAULT_LIQUIDATED_OUTPUT)
    parser.add_argument("--output", default=DEFAULT_DATASET_OUTPUT)
    parser.add_argument(
        "--price-source",
        choices=("subgraph", "historical", "live"),
        default="subgraph",
        help=(
            "subgraph: use snapshot prices embedded at extraction time; "
            "historical: CoinGecko daily prices for the snapshot timestamp; "
            "live: current CoinGecko spot prices (live scoring only)."
        ),
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def is_open_position(position: dict[str, Any]) -> bool:
    """Keep positions that still have a positive on-chain balance."""
    balance = _as_float(position.get("balance"), 0.0)
    if balance <= 0:
        return False
    closed_block = position.get("blockNumberClosed")
    if closed_block not in (None, "", "0", 0):
        return False
    if position.get("hashClosed"):
        return False
    return True


def _position_symbol(position: dict[str, Any]) -> str:
    asset = position.get("asset") or {}
    market = position.get("market") or {}
    input_token = market.get("inputToken") or {}
    return str(asset.get("symbol") or input_token.get("symbol") or "UNKNOWN")


def _position_decimals(position: dict[str, Any]) -> int:
    asset = position.get("asset") or {}
    market = position.get("market") or {}
    input_token = market.get("inputToken") or {}
    return _as_int(asset.get("decimals", input_token.get("decimals", 18)), 18)


def _subgraph_price(position: dict[str, Any]) -> Any:
    market = position.get("market") or {}
    asset = position.get("asset") or {}
    input_token = market.get("inputToken") or {}
    for candidate in (
        market.get("inputTokenPriceUSD"),
        asset.get("lastPriceUSD"),
        input_token.get("lastPriceUSD"),
    ):
        if candidate not in (None, ""):
            return candidate
    return None


def _liquidation_threshold_ratio(position: dict[str, Any]) -> float:
    market = position.get("market") or {}
    raw = _as_float(market.get("liquidationThreshold"), 0.0)
    if raw > 1.0:
        return raw / 100.0
    return raw


def _counts_as_collateral(position: dict[str, Any]) -> bool:
    if position.get("side") != "LENDER":
        return False
    is_collateral = position.get("isCollateral")
    if is_collateral is None:
        market = position.get("market") or {}
        return bool(market.get("canUseAsCollateral", True))
    return bool(is_collateral)


def parse_positions_in_usd(
    positions: list[dict[str, Any]],
    live_prices: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    total_collateral_usd = 0.0
    total_debt_usd = 0.0
    collateral_by_symbol: dict[str, float] = {}
    debt_by_symbol: dict[str, float] = {}
    num_lend_positions = 0
    num_borrow_positions = 0
    weighted_threshold_usd = 0.0
    unpriced_assets: list[str] = []

    for position in positions:
        if not is_open_position(position):
            continue

        decimals = _position_decimals(position)
        symbol = _position_symbol(position)
        side = position.get("side")
        adjusted_balance = _as_float(position.get("balance")) / (10**decimals)
        price_usd, price_source = resolve_token_price_usd(
            symbol,
            subgraph_price=_subgraph_price(position),
            live_prices=live_prices,
        )
        if price_source == "missing":
            unpriced_assets.append(symbol)
        value_usd = adjusted_balance * price_usd

        if side == "LENDER":
            num_lend_positions += 1
            if _counts_as_collateral(position):
                total_collateral_usd += value_usd
                collateral_by_symbol[symbol] = collateral_by_symbol.get(symbol, 0.0) + value_usd
                weighted_threshold_usd += value_usd * _liquidation_threshold_ratio(position)
        elif side == "BORROWER":
            total_debt_usd += value_usd
            num_borrow_positions += 1
            debt_by_symbol[symbol] = debt_by_symbol.get(symbol, 0.0) + value_usd

    debt_stable_usd = sum(
        value for symbol, value in debt_by_symbol.items() if symbol in STABLE_SYMBOLS
    )
    collateral_volatile_usd = sum(
        value for symbol, value in collateral_by_symbol.items() if symbol in VOLATILE_SYMBOLS
    )
    debt_stable_share = debt_stable_usd / total_debt_usd if total_debt_usd > 0 else 0.0
    collateral_volatile_share = (
        collateral_volatile_usd / total_collateral_usd if total_collateral_usd > 0 else 0.0
    )
    debt_concentration_hhi = (
        sum((value / total_debt_usd) ** 2 for value in debt_by_symbol.values())
        if total_debt_usd > 0
        else 0.0
    )
    collateral_concentration_hhi = (
        sum((value / total_collateral_usd) ** 2 for value in collateral_by_symbol.values())
        if total_collateral_usd > 0
        else 0.0
    )

    if total_debt_usd > 0:
        health_factor = weighted_threshold_usd / total_debt_usd
    else:
        health_factor = math.nan

    is_insolvent = int(total_collateral_usd == 0 and total_debt_usd > 0)
    if total_collateral_usd > 0:
        ltv = total_debt_usd / total_collateral_usd
    elif total_debt_usd > 0:
        ltv = math.nan
    else:
        ltv = 0.0

    return {
        "total_collateral_usd": total_collateral_usd,
        "total_debt_usd": total_debt_usd,
        "num_lend_positions": num_lend_positions,
        "num_borrow_positions": num_borrow_positions,
        "num_positions": num_lend_positions + num_borrow_positions,
        "num_debt_assets": len(debt_by_symbol),
        "debt_stable_share": debt_stable_share,
        "collateral_volatile_share": collateral_volatile_share,
        "debt_concentration_hhi": debt_concentration_hhi,
        "collateral_concentration_hhi": collateral_concentration_hhi,
        "health_factor": health_factor,
        "ltv": ltv,
        "is_insolvent": is_insolvent,
        "unpriced_assets": unpriced_assets,
        "weighted_liquidation_threshold_usd": weighted_threshold_usd,
    }


def should_include_account(metrics: dict[str, Any]) -> bool:
    """Apply identical inclusion rules to healthy and liquidated accounts."""
    collat_usd = metrics["total_collateral_usd"]
    debt_usd = metrics["total_debt_usd"]
    if collat_usd == 0 and debt_usd == 0:
        return False
    if debt_usd == 0:
        return False
    return True


def _price_cache_for_record(
    record: dict[str, Any],
    price_source: str,
    historical_cache: dict[int, dict[str, dict[str, float]]],
    live_prices: dict[str, dict[str, float]] | None,
) -> dict[str, dict[str, float]] | None:
    if price_source == "subgraph":
        return None
    if price_source == "live":
        return live_prices
    timestamp = record.get("snapshot_timestamp") or record.get("liquidation_timestamp")
    if timestamp is None:
        LOGGER.warning(
            "Record %s has no snapshot timestamp; historical prices unavailable",
            record.get("id"),
        )
        return live_prices
    day_key = int(timestamp) // 86400
    if day_key not in historical_cache:
        historical_cache[day_key] = fetch_historical_prices(int(timestamp))
    return historical_cache[day_key]


def load_feature_rows(
    input_path: Path,
    is_liquidated_source: bool,
    price_source: str = "subgraph",
    live_prices: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    LOGGER.info("Processing source file: %s", input_path)
    records: list[dict[str, Any]] = []
    historical_cache: dict[int, dict[str, dict[str, float]]] = {}
    if not input_path.exists():
        LOGGER.warning("Source file not found: %s", input_path)
        return pd.DataFrame(records)

    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                account = json.loads(line)
            except json.JSONDecodeError:
                LOGGER.warning(
                    "Skipping malformed JSON line %s in %s",
                    line_number,
                    input_path,
                )
                continue

            prices = _price_cache_for_record(account, price_source, historical_cache, live_prices)
            metrics = parse_positions_in_usd(account.get("positions") or [], prices)
            if metrics["unpriced_assets"]:
                LOGGER.warning(
                    "Account %s has unpriced assets: %s",
                    account.get("id"),
                    sorted(set(metrics["unpriced_assets"])),
                )
            if not should_include_account(metrics):
                continue

            snapshot_timestamp = account.get("snapshot_timestamp")
            if snapshot_timestamp is None:
                snapshot_timestamp = account.get("liquidation_timestamp")

            records.append(
                {
                    "account_id": account["id"],
                    "sample_id": account.get("sample_id", account["id"]),
                    "snapshot_block": account.get("snapshot_block"),
                    "snapshot_timestamp": snapshot_timestamp,
                    "total_collateral_usd": metrics["total_collateral_usd"],
                    "total_debt_usd": metrics["total_debt_usd"],
                    "ltv": metrics["ltv"],
                    "health_factor": metrics["health_factor"],
                    "is_insolvent": metrics["is_insolvent"],
                    "num_positions": metrics["num_positions"],
                    "num_lend_positions": metrics["num_lend_positions"],
                    "num_borrow_positions": metrics["num_borrow_positions"],
                    "num_debt_assets": metrics["num_debt_assets"],
                    "debt_stable_share": metrics["debt_stable_share"],
                    "collateral_volatile_share": metrics["collateral_volatile_share"],
                    "debt_concentration_hhi": metrics["debt_concentration_hhi"],
                    "collateral_concentration_hhi": metrics["collateral_concentration_hhi"],
                    "is_liquidated": 1 if is_liquidated_source else 0,
                }
            )
    return pd.DataFrame(records)


def build_dataset(
    healthy_path: Path,
    liquidated_path: Path,
    price_source: str = "subgraph",
) -> pd.DataFrame:
    live_prices = None
    if price_source in {"live", "historical"}:
        live_prices = fetch_live_prices() if price_source == "live" else None

    healthy = load_feature_rows(
        healthy_path,
        is_liquidated_source=False,
        price_source=price_source,
        live_prices=live_prices,
    )
    liquidated = load_feature_rows(
        liquidated_path,
        is_liquidated_source=True,
        price_source=price_source,
        live_prices=live_prices,
    )

    if not liquidated.empty:
        liquidated = liquidated.sort_values(
            by=["snapshot_timestamp", "snapshot_block"],
            na_position="last",
        ).drop_duplicates(subset="account_id", keep="first")

    if not healthy.empty and not liquidated.empty:
        liquidated_ids = set(liquidated["account_id"].astype(str))
        healthy = healthy[~healthy["account_id"].astype(str).isin(liquidated_ids)]

    frames = [frame for frame in (healthy, liquidated) if not frame.empty]
    if not frames:
        return pd.DataFrame()
    dataset = pd.concat(frames, ignore_index=True)
    dataset = dataset.drop_duplicates(subset=["account_id", "snapshot_block"], keep="last")
    return dataset.reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    if args.price_source == "live":
        LOGGER.warning(
            "Live CoinGecko prices value every snapshot with today's market. "
            "Use this only for live scoring, not historical training sets."
        )
    dataset = build_dataset(
        Path(args.healthy),
        Path(args.liquidated),
        price_source=args.price_source,
    )
    output_path = Path(args.output)
    dataset.to_csv(output_path, index=False)
    LOGGER.info(
        "Wrote %s rows to %s (positives=%s)",
        len(dataset),
        output_path,
        int(dataset["is_liquidated"].sum()) if not dataset.empty else 0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
