"""Healthy extraction pagination and checkpoint tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from extract import extract_healthy_accounts
from tests.conftest import make_position


class ScriptedClient:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self.pages = pages
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((query, variables or {}))
        if not self.pages:
            raise AssertionError(f"Unexpected GraphQL call: {query[:40]}")
        return self.pages.pop(0)


def test_healthy_extraction_records_snapshot_and_resumes(tmp_path: Path) -> None:
    first_page = {
        "_meta": {"block": {"number": 1234, "timestamp": 1700000000}},
        "accounts": [
            {
                "id": "0xaaa",
                "liquidationCount": 0,
                "openPositionCount": 1,
                "positions": [make_position()],
            }
        ],
    }
    second_page = {
        "_meta": {"block": {"number": 1234, "timestamp": 1700000000}},
        "accounts": [],
    }
    client = ScriptedClient([first_page, second_page])
    output = tmp_path / "healthy.jsonl"
    ckpt = tmp_path / "ckpt"

    written = extract_healthy_accounts(
        client=client,  # type: ignore[arg-type]
        output_path=output,
        checkpoint_dir=ckpt,
        page_size=1,
        resume=False,
        overwrite=True,
        sleep_seconds=0,
    )
    assert written == 1
    assert '"snapshot_block": 1234' in output.read_text(encoding="utf-8")

    resume_client = ScriptedClient([second_page])
    extract_healthy_accounts(
        client=resume_client,  # type: ignore[arg-type]
        output_path=output,
        checkpoint_dir=ckpt,
        resume=True,
        overwrite=False,
        sleep_seconds=0,
    )
    assert resume_client.calls[0][1]["lastId"] == "0xaaa"
