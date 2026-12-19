"""Pagination and pre-liquidation snapshot tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from extract_liquidated import (
    extract_liquidated_accounts,
    next_liquidation_cursor,
    snapshot_block_for_event,
)
from tests.conftest import make_account, make_position


class ScriptedClient:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self.pages = pages
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((query, variables or {}))
        if not self.pages:
            raise AssertionError("Unexpected GraphQL call")
        return self.pages.pop(0)


def test_cursor_advances_with_event_id_not_liquidatee_id() -> None:
    events = [
        {"id": "0xaaa1", "liquidatee": {"id": "0xuser1"}},
        {"id": "0xbbb2", "liquidatee": {"id": "0xuser2"}},
    ]
    assert next_liquidation_cursor(events, "") == "0xbbb2"
    assert next_liquidation_cursor(events, "") != "0xuser2"


def test_snapshot_block_is_prior_to_liquidation_block() -> None:
    assert snapshot_block_for_event({"blockNumber": "500"}) == 499


def test_liquidated_extraction_uses_event_cursor_and_time_travel(tmp_path: Path) -> None:
    event_page = {
        "liquidates": [
            {
                "id": "0xevent1",
                "hash": "0xhash1",
                "timestamp": "1700000100",
                "blockNumber": "1000",
                "liquidatee": {"id": "0xborrower"},
            }
        ]
    }
    account_page = {
        "accounts": [
            make_account(
                "0xborrower",
                [
                    make_position(side="LENDER", symbol="WETH", price="2000"),
                    make_position(
                        position_id="pos-2",
                        side="BORROWER",
                        symbol="USDC",
                        decimals=6,
                        balance="500000000",
                        price="1",
                    ),
                ],
            )
        ],
        "_meta": {"block": {"number": 999, "timestamp": 1700000090}},
    }
    client = ScriptedClient([event_page, account_page, {"liquidates": []}])
    output = tmp_path / "liquidated.jsonl"

    written = extract_liquidated_accounts(
        client=client,  # type: ignore[arg-type]
        output_path=output,
        checkpoint_dir=tmp_path / "ckpt",
        page_size=1,
        resume=False,
        overwrite=True,
        sleep_seconds=0,
    )

    assert written == 1
    liquidation_call = client.calls[0]
    assert liquidation_call[1]["lastId"] == ""
    snapshot_call = client.calls[1]
    assert snapshot_call[1]["block"] == 999
    second_page_call = client.calls[2]
    assert second_page_call[1]["lastId"] == "0xevent1"

    saved = output.read_text(encoding="utf-8").strip()
    assert "0xborrower" in saved
    assert '"snapshot_block": 999' in saved
    assert '"is_liquidated": 1' in saved


def test_resume_uses_persisted_event_cursor(tmp_path: Path) -> None:
    output = tmp_path / "liquidated.jsonl"
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "extract_liquidated.json").write_text(
        '{"last_id": "0xevent1", "pages_completed": 1}\n',
        encoding="utf-8",
    )
    client = ScriptedClient([{"liquidates": []}])

    extract_liquidated_accounts(
        client=client,  # type: ignore[arg-type]
        output_path=output,
        checkpoint_dir=ckpt_dir,
        resume=True,
        overwrite=False,
        sleep_seconds=0,
    )

    assert client.calls[0][1]["lastId"] == "0xevent1"


def test_max_pages_stops_extraction(tmp_path: Path) -> None:
    event_page = {
        "liquidates": [
            {
                "id": "0xevent1",
                "hash": "0xhash1",
                "timestamp": "1700000100",
                "blockNumber": "1000",
                "liquidatee": {"id": "0xborrower"},
            }
        ]
    }
    account_page = {
        "accounts": [
            make_account(
                "0xborrower",
                [make_position(side="BORROWER", symbol="USDC", decimals=6, price="1")],
            )
        ]
    }
    client = ScriptedClient([event_page, account_page, event_page, account_page])
    written = extract_liquidated_accounts(
        client=client,  # type: ignore[arg-type]
        output_path=tmp_path / "out.jsonl",
        checkpoint_dir=tmp_path / "ckpt",
        max_pages=1,
        resume=False,
        overwrite=True,
        sleep_seconds=0,
    )
    assert written == 1
    assert len(client.calls) == 2
