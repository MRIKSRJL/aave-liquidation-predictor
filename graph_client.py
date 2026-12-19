"""Shared The Graph GraphQL client with retries and header-based auth."""

from __future__ import annotations

import logging
import random
import time
from typing import Any

import requests

from config import (
    GRAPH_GATEWAY_URL,
    MAX_RETRIES,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BACKOFF_BASE_SECONDS,
    RETRY_JITTER_SECONDS,
    is_placeholder_api_key,
    load_graph_api_key,
)

LOGGER = logging.getLogger(__name__)


class GraphClientError(RuntimeError):
    """Raised when a GraphQL request cannot be completed successfully."""


class GraphClient:
    """HTTP GraphQL client that authenticates with a Bearer token."""

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str = GRAPH_GATEWAY_URL,
        timeout_seconds: int = REQUEST_TIMEOUT_SECONDS,
        max_retries: int = MAX_RETRIES,
        session: requests.Session | None = None,
        sleep_fn: Any = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.api_key = load_graph_api_key() if api_key is None else api_key
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.sleep_fn = sleep_fn
        self.rng = rng or random.Random()

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> GraphClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def validate_api_key(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "GRAPH_API_KEY is missing in .env"
        if is_placeholder_api_key(self.api_key):
            return False, "GRAPH_API_KEY is still a placeholder value"
        return True, "GRAPH_API_KEY is present"

    def preflight(self) -> dict[str, Any]:
        """Fail fast on missing credentials or an unreachable subgraph."""
        is_valid, message = self.validate_api_key()
        if not is_valid:
            raise GraphClientError(f"Preflight failed: {message}")

        payload = self.execute("{ _meta { block { number timestamp hash } } }")
        meta = payload.get("_meta") or {}
        block = meta.get("block") or {}
        if "number" not in block:
            raise GraphClientError("Preflight failed: subgraph _meta.block is missing")
        LOGGER.info(
            "Graph preflight passed at block %s (timestamp %s)",
            block.get("number"),
            block.get("timestamp"),
        )
        return meta

    def execute(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a GraphQL query and return the `data` object."""
        last_error = "unknown_error"
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.post(
                    self.endpoint,
                    json={"query": query, "variables": variables or {}},
                    headers=self.auth_headers(),
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as error:
                last_error = f"network_error: {error}"
                LOGGER.warning(
                    "Retry %s/%s network error: %s",
                    attempt,
                    self.max_retries,
                    error,
                )
                self._backoff(attempt)
                continue

            if response.status_code != 200:
                last_error = f"http_error_{response.status_code}"
                LOGGER.warning(
                    "Retry %s/%s HTTP %s: %s",
                    attempt,
                    self.max_retries,
                    response.status_code,
                    response.text[:300],
                )
                if response.status_code in {401, 403}:
                    raise GraphClientError(
                        f"Graph gateway rejected the API key (HTTP {response.status_code})"
                    )
                self._backoff(attempt)
                continue

            try:
                payload = response.json()
            except ValueError:
                last_error = "invalid_json"
                LOGGER.warning(
                    "Retry %s/%s invalid JSON response",
                    attempt,
                    self.max_retries,
                )
                self._backoff(attempt)
                continue

            errors = payload.get("errors") or []
            if errors:
                last_error = "graphql_error"
                message = str(errors[0].get("message", "")).lower()
                LOGGER.warning(
                    "Retry %s/%s GraphQL errors: %s",
                    attempt,
                    self.max_retries,
                    errors,
                )
                if "api key" in message or "auth" in message:
                    raise GraphClientError("Graph API key is invalid, revoked, or unauthorized")
                self._backoff(attempt)
                continue

            data = payload.get("data")
            if not isinstance(data, dict):
                last_error = "missing_data"
                LOGGER.warning(
                    "Retry %s/%s GraphQL payload missing data object",
                    attempt,
                    self.max_retries,
                )
                self._backoff(attempt)
                continue
            return data

        raise GraphClientError(
            f"GraphQL request failed after {self.max_retries} attempts: {last_error}"
        )

    def _backoff(self, attempt: int) -> None:
        if attempt >= self.max_retries:
            return
        delay = RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
        delay += self.rng.uniform(0.0, RETRY_JITTER_SECONDS)
        self.sleep_fn(delay)
