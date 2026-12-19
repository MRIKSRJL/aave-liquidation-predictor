"""Tests for the shared GraphQL client."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest
import requests

from graph_client import GraphClient, GraphClientError


class DummyResponse:
    def __init__(
        self,
        status_code: int = 200,
        payload: dict[str, Any] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._payload = payload if payload is not None else {"data": {"ok": True}}
        self.text = text or str(self._payload)

    def json(self) -> dict[str, Any]:
        if self._payload is None:
            raise ValueError("invalid")
        return self._payload


def test_api_key_is_sent_as_bearer_header_not_url() -> None:
    session = Mock()
    session.post.return_value = DummyResponse(payload={"data": {"_meta": {"block": {"number": 1}}}})
    client = GraphClient(
        api_key="secret-key",
        endpoint="https://gateway.thegraph.com/api/subgraphs/id/abc",
        session=session,
        sleep_fn=lambda _: None,
    )

    client.execute("{ ping }")

    args, kwargs = session.post.call_args
    assert "secret-key" not in args[0]
    assert kwargs["headers"]["Authorization"] == "Bearer secret-key"
    assert "api/secret-key" not in client.endpoint


def test_placeholder_key_fails_preflight() -> None:
    client = GraphClient(api_key="your_graph_api_key_here", session=Mock())
    with pytest.raises(GraphClientError, match="placeholder"):
        client.preflight()


def test_retries_transient_http_errors_then_succeeds() -> None:
    session = Mock()
    session.post.side_effect = [
        DummyResponse(status_code=502, payload={"error": "bad gateway"}, text="bad"),
        DummyResponse(payload={"data": {"accounts": []}}),
    ]
    sleeps: list[float] = []
    client = GraphClient(
        api_key="secret-key",
        session=session,
        sleep_fn=sleeps.append,
        max_retries=3,
    )

    data = client.execute("{ accounts { id } }")

    assert data == {"accounts": []}
    assert session.post.call_count == 2
    assert sleeps


def test_graphql_errors_are_retried_and_eventually_raise() -> None:
    session = Mock()
    session.post.return_value = DummyResponse(
        payload={"errors": [{"message": "indexing in progress"}]}
    )
    client = GraphClient(
        api_key="secret-key",
        session=session,
        sleep_fn=lambda _: None,
        max_retries=2,
    )

    with pytest.raises(GraphClientError, match="graphql_error"):
        client.execute("{ accounts { id } }")
    assert session.post.call_count == 2


def test_auth_http_error_fails_fast() -> None:
    session = Mock()
    session.post.return_value = DummyResponse(status_code=401, payload={}, text="nope")
    client = GraphClient(api_key="secret-key", session=session, sleep_fn=lambda _: None)

    with pytest.raises(GraphClientError, match="rejected the API key"):
        client.execute("{ ping }")
    assert session.post.call_count == 1


def test_network_error_retries() -> None:
    session = Mock()
    session.post.side_effect = [
        requests.ConnectionError("boom"),
        DummyResponse(payload={"data": {"ok": True}}),
    ]
    client = GraphClient(
        api_key="secret-key",
        session=session,
        sleep_fn=lambda _: None,
        max_retries=3,
    )
    assert client.execute("{ ping }") == {"ok": True}
