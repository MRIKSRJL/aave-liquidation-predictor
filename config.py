"""Shared configuration for the Aave liquidation-risk pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

SUBGRAPH_ID = "6yuf1C49aWEscgk5n9D1DekeG1BCk5Z9imJYJT3sVmAT"
GRAPH_GATEWAY_URL = f"https://gateway.thegraph.com/api/subgraphs/id/{SUBGRAPH_ID}"

PLACEHOLDER_API_KEYS = frozenset(
    {
        "your_graph_api_key_here",
        "your_api_key_here",
    }
)

DEFAULT_HEALTHY_OUTPUT = "aave_raw_users.jsonl"
DEFAULT_LIQUIDATED_OUTPUT = "aave_liquidated_users.jsonl"
DEFAULT_DATASET_OUTPUT = "aave_dataset_advanced.csv"
DEFAULT_CHECKPOINT_DIR = Path(".checkpoints")
DEFAULT_ARTIFACTS_DIR = Path("artifacts")

DEFAULT_PAGE_SIZE = 100
MAX_PAGE_SIZE = 1000
DEFAULT_POSITION_PAGE_SIZE = 1000
REQUEST_TIMEOUT_SECONDS = 60
MAX_RETRIES = 5
RETRY_BACKOFF_BASE_SECONDS = 1.0
RETRY_JITTER_SECONDS = 0.25
SLEEP_BETWEEN_PAGES_SECONDS = 0.2

RANDOM_STATE = 42
FALSE_NEGATIVE_COST = 5.0
FALSE_POSITIVE_COST = 1.0
INSOLVENT_LTV_SENTINEL = 1_000_000.0


def normalize_api_key(raw_key: str | None) -> str:
    """Strip wrapping quotes and whitespace from an API key value."""
    if raw_key is None:
        return ""
    return raw_key.strip().strip('"').strip("'")


def load_graph_api_key() -> str:
    """Load GRAPH_API_KEY from the environment."""
    return normalize_api_key(os.getenv("GRAPH_API_KEY"))


def is_placeholder_api_key(api_key: str) -> bool:
    """Return True when the key is empty or still a documented placeholder."""
    normalized = normalize_api_key(api_key).lower()
    return (not normalized) or normalized in PLACEHOLDER_API_KEYS
