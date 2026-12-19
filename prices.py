"""Token maps and USD price resolution for Aave Polygon assets."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import requests

LOGGER = logging.getLogger(__name__)

# Aave symbol -> CoinGecko ID. Includes current and historical Polygon reserves.
TOKEN_MAP: dict[str, str] = {
    "WBTC": "bitcoin",
    "WETH": "ethereum",
    "WMATIC": "matic-network",
    "MATIC": "matic-network",
    "POL": "polygon-ecosystem-token",
    "WPOL": "polygon-ecosystem-token",
    "USDC": "usd-coin",
    "USDC.e": "usd-coin",
    "USDCe": "usd-coin",
    "USDCn": "usd-coin",
    "USDT": "tether",
    "USDT0": "tether",
    "DAI": "dai",
    "AAVE": "aave",
    "LINK": "chainlink",
    "CRV": "curve-dao-token",
    "BAL": "balancer",
    "SUSHI": "sushi",
    "GHST": "aavegotchi",
    "wstETH": "wrapped-steth",
    "WSTETH": "wrapped-steth",
    "stMATIC": "lido-staked-matic",
    "STMATIC": "lido-staked-matic",
    "MaticX": "stader-maticx",
    "MATICX": "stader-maticx",
    "miMATIC": "mai",
    "MAI": "mai",
    "AGEUR": "ageur",
    "agEUR": "ageur",
    "EURS": "stasis-eurs",
    "JEUR": "jarvis-synthetic-euro",
    "EURA": "ageur",
}

STABLE_SYMBOLS = {
    "USDC",
    "USDC.e",
    "USDCe",
    "USDCn",
    "USDT",
    "USDT0",
    "DAI",
    "miMATIC",
    "MAI",
    "EURS",
    "JEUR",
    "AGEUR",
    "agEUR",
    "EURA",
}
VOLATILE_SYMBOLS = {
    "WBTC",
    "WETH",
    "WMATIC",
    "MATIC",
    "POL",
    "WPOL",
    "AAVE",
    "LINK",
    "CRV",
    "BAL",
    "SUSHI",
    "GHST",
    "wstETH",
    "WSTETH",
    "stMATIC",
    "STMATIC",
    "MaticX",
    "MATICX",
}

FALLBACK_PRICES_USD: dict[str, float] = {
    "bitcoin": 65000.0,
    "ethereum": 3500.0,
    "matic-network": 0.70,
    "polygon-ecosystem-token": 0.70,
    "usd-coin": 1.0,
    "tether": 1.0,
    "dai": 1.0,
    "aave": 100.0,
    "chainlink": 15.0,
    "curve-dao-token": 0.50,
    "balancer": 4.0,
    "sushi": 1.0,
    "aavegotchi": 0.10,
    "wrapped-steth": 3800.0,
    "lido-staked-matic": 0.80,
    "stader-maticx": 0.80,
    "mai": 1.0,
    "ageur": 1.08,
    "stasis-eurs": 1.08,
    "jarvis-synthetic-euro": 1.08,
}

COINGECKO_TIMEOUT_SECONDS = 10
MAX_PRICE_RETRIES = 3


def fallback_price_payload() -> dict[str, dict[str, float]]:
    return {coin_id: {"usd": price} for coin_id, price in FALLBACK_PRICES_USD.items()}


def _request_json(url: str) -> dict[str, Any] | None:
    for attempt in range(1, MAX_PRICE_RETRIES + 1):
        try:
            response = requests.get(url, timeout=COINGECKO_TIMEOUT_SECONDS)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                return payload
            LOGGER.warning("CoinGecko returned a non-object payload")
        except (requests.RequestException, ValueError) as error:
            LOGGER.warning(
                "CoinGecko retry %s/%s failed: %s",
                attempt,
                MAX_PRICE_RETRIES,
                error,
            )
            if attempt < MAX_PRICE_RETRIES:
                time.sleep(attempt)
    return None


def fetch_live_prices() -> dict[str, dict[str, float]]:
    """Fetch current CoinGecko spot prices, falling back to static references."""
    coin_ids = ",".join(sorted(set(TOKEN_MAP.values())))
    url = f"https://api.coingecko.com/api/v3/simple/price?ids={coin_ids}&vs_currencies=usd"
    LOGGER.info("Fetching live CoinGecko prices")
    payload = _request_json(url)
    if payload:
        return payload
    LOGGER.warning("Falling back to static reference prices after CoinGecko failures")
    return fallback_price_payload()


def fetch_historical_prices(timestamp: int) -> dict[str, dict[str, float]]:
    """Fetch CoinGecko daily historical prices for a unix timestamp."""
    date_str = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%d-%m-%Y")
    prices: dict[str, dict[str, float]] = {}
    for coin_id in sorted(set(TOKEN_MAP.values())):
        url = (
            f"https://api.coingecko.com/api/v3/coins/{coin_id}/history"
            f"?date={date_str}&localization=false"
        )
        payload = _request_json(url)
        market_data = (payload or {}).get("market_data") or {}
        current_price = (market_data.get("current_price") or {}).get("usd")
        if current_price is None:
            LOGGER.warning(
                "No historical CoinGecko price for %s on %s",
                coin_id,
                date_str,
            )
            continue
        prices[coin_id] = {"usd": float(current_price)}
        time.sleep(0.15)
    if prices:
        return prices
    LOGGER.warning(
        "Historical CoinGecko lookup failed for %s; using static fallbacks",
        date_str,
    )
    return fallback_price_payload()


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed < 0:
        return None
    return parsed


def resolve_token_price_usd(
    symbol: str,
    subgraph_price: Any = None,
    live_prices: dict[str, dict[str, float]] | None = None,
) -> tuple[float, str]:
    """Resolve a USD price, preferring snapshot subgraph prices."""
    snapshot_price = _to_float(subgraph_price)
    if snapshot_price is not None and snapshot_price > 0:
        return snapshot_price, "subgraph"

    coin_id = TOKEN_MAP.get(symbol)
    if live_prices and coin_id:
        live_price = _to_float((live_prices.get(coin_id) or {}).get("usd"))
        if live_price is not None and live_price > 0:
            return live_price, "coingecko"

    if coin_id and coin_id in FALLBACK_PRICES_USD:
        LOGGER.warning(
            "Using static fallback price for %s (%s)",
            symbol,
            coin_id,
        )
        return FALLBACK_PRICES_USD[coin_id], "fallback"

    LOGGER.warning("No USD price available for asset %s; treating as unpriced", symbol)
    return 0.0, "missing"
