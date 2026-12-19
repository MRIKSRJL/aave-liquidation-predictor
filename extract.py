"""Extract Aave account snapshots from The Graph with resumable pagination."""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from checkpoint import (
    append_jsonl,
    checkpoint_path,
    load_checkpoint,
    load_seen_ids,
    reset_output,
    save_checkpoint,
)
from config import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_HEALTHY_OUTPUT,
    DEFAULT_PAGE_SIZE,
    DEFAULT_POSITION_PAGE_SIZE,
    MAX_PAGE_SIZE,
    SLEEP_BETWEEN_PAGES_SECONDS,
)
from graph_client import GraphClient
from logging_config import configure_logging
from queries import (
    ACCOUNT_POSITIONS_PAGE_LATEST_QUERY,
    ACCOUNT_POSITIONS_PAGE_QUERY,
    HEALTHY_ACCOUNTS_LATEST_QUERY,
    HEALTHY_ACCOUNTS_QUERY,
)

LOGGER = logging.getLogger(__name__)
ProgressCallback = Callable[[dict[str, Any]], None]


def notify_progress(callback: ProgressCallback | None, payload: dict[str, Any]) -> None:
    """Invoke an optional progress callback used by the web UI."""
    if callback is not None:
        callback(payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract Aave account snapshots. By default this uses the latest "
            "indexed subgraph block (live mode). Pass --snapshot-block to "
            "time-travel to a historical block."
        )
    )
    parser.add_argument("--output", default=DEFAULT_HEALTHY_OUTPUT)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Stop after this many pages (useful for smoke tests).",
    )
    parser.add_argument(
        "--snapshot-block",
        default="latest",
        help="latest, or an integer Polygon block number for time-travel.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=str(DEFAULT_CHECKPOINT_DIR),
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from the persisted last_id checkpoint when present.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing output/checkpoint and start from the beginning.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _clamp_page_size(page_size: int) -> int:
    if page_size < 1:
        raise ValueError("--page-size must be >= 1")
    return min(page_size, MAX_PAGE_SIZE)


def _parse_snapshot_block(raw_value: str) -> int | None:
    if raw_value == "latest":
        return None
    try:
        block_number = int(raw_value)
    except ValueError as error:
        raise ValueError("--snapshot-block must be 'latest' or an integer") from error
    if block_number < 1:
        raise ValueError("--snapshot-block must be >= 1")
    return block_number


def fetch_remaining_positions(
    client: GraphClient,
    account_id: str,
    existing_positions: list[dict[str, Any]],
    snapshot_block: int | None,
    position_page_size: int = DEFAULT_POSITION_PAGE_SIZE,
) -> list[dict[str, Any]]:
    """Paginate nested positions when the first page is saturated."""
    positions = list(existing_positions)
    if len(existing_positions) < position_page_size:
        return positions

    last_id = str(existing_positions[-1]["id"])
    while True:
        if snapshot_block is None:
            data = client.execute(
                ACCOUNT_POSITIONS_PAGE_LATEST_QUERY,
                {
                    "accountId": account_id,
                    "lastId": last_id,
                    "positionFirst": position_page_size,
                },
            )
        else:
            data = client.execute(
                ACCOUNT_POSITIONS_PAGE_QUERY,
                {
                    "accountId": account_id,
                    "lastId": last_id,
                    "positionFirst": position_page_size,
                    "block": snapshot_block,
                },
            )
        page = data.get("positions") or []
        if not page:
            break
        positions.extend(page)
        new_last_id = str(page[-1]["id"])
        if new_last_id == last_id:
            LOGGER.warning(
                "Position pagination stalled for account %s at id %s",
                account_id,
                last_id,
            )
            break
        last_id = new_last_id
        if len(page) < position_page_size:
            break
    return positions


def enrich_account_snapshot(
    client: GraphClient,
    account: dict[str, Any],
    snapshot_block: int,
    snapshot_timestamp: int | None,
    is_liquidated: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    positions = fetch_remaining_positions(
        client,
        account_id=str(account["id"]),
        existing_positions=list(account.get("positions") or []),
        snapshot_block=snapshot_block,
    )
    record = {
        "id": account["id"],
        "liquidationCount": account.get("liquidationCount", 0),
        "openPositionCount": account.get("openPositionCount", 0),
        "positions": positions,
        "snapshot_block": snapshot_block,
        "snapshot_timestamp": snapshot_timestamp,
        "is_liquidated": is_liquidated,
        "sample_source": "healthy",
    }
    if extra:
        record.update(extra)
    return record


def fetch_healthy_page(
    client: GraphClient,
    last_id: str,
    page_size: int,
    snapshot_block: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    variables: dict[str, Any] = {
        "lastId": last_id,
        "pageSize": page_size,
        "positionFirst": DEFAULT_POSITION_PAGE_SIZE,
    }
    if snapshot_block is None:
        data = client.execute(HEALTHY_ACCOUNTS_LATEST_QUERY, variables)
    else:
        variables["block"] = snapshot_block
        data = client.execute(HEALTHY_ACCOUNTS_QUERY, variables)
    accounts = data.get("accounts") or []
    meta_block = ((data.get("_meta") or {}).get("block")) or {}
    return accounts, meta_block


def extract_healthy_accounts(
    client: GraphClient,
    output_path: Path,
    checkpoint_dir: Path,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int | None = None,
    snapshot_block: int | None = None,
    resume: bool = True,
    overwrite: bool = False,
    sleep_seconds: float = SLEEP_BETWEEN_PAGES_SECONDS,
    progress_callback: ProgressCallback | None = None,
) -> int:
    page_size = _clamp_page_size(page_size)
    ckpt_path = checkpoint_path(checkpoint_dir, "extract_healthy")

    if overwrite:
        reset_output(output_path)
        if ckpt_path.exists():
            ckpt_path.unlink()

    checkpoint = load_checkpoint(ckpt_path) if resume and not overwrite else {}
    last_id = str(checkpoint.get("last_id") or "")
    pages_completed = int(checkpoint.get("pages_completed") or 0)
    seen_ids = load_seen_ids(output_path) if resume and not overwrite else set()

    LOGGER.info("Starting healthy-account extraction to %s", output_path)
    if last_id:
        LOGGER.info("Resuming from last_id=%s after %s pages", last_id, pages_completed)

    total_written = 0
    pages_this_run = 0
    while True:
        if max_pages is not None and pages_this_run >= max_pages:
            LOGGER.info("Reached --max-pages=%s; stopping", max_pages)
            break

        accounts, meta_block = fetch_healthy_page(client, last_id, page_size, snapshot_block)
        if not accounts:
            LOGGER.info("No more accounts returned; extraction complete")
            break

        resolved_block = snapshot_block
        if resolved_block is None:
            resolved_block = int(meta_block["number"])
        snapshot_timestamp = (
            int(meta_block["timestamp"]) if meta_block.get("timestamp") is not None else None
        )

        page_records: list[dict[str, Any]] = []
        for account in accounts:
            account_id = str(account["id"])
            if account_id in seen_ids:
                continue
            record = enrich_account_snapshot(
                client,
                account,
                snapshot_block=resolved_block,
                snapshot_timestamp=snapshot_timestamp,
                is_liquidated=0,
            )
            page_records.append(record)
            seen_ids.add(account_id)

        new_last_id = str(accounts[-1]["id"])
        if new_last_id == last_id:
            LOGGER.error("Non-advancing account pagination cursor at %s", last_id)
            break

        written = append_jsonl(page_records, output_path)
        total_written += written
        last_id = new_last_id
        pages_completed += 1
        pages_this_run += 1
        save_checkpoint(
            ckpt_path,
            {
                "last_id": last_id,
                "pages_completed": pages_completed,
                "output": str(output_path),
                "snapshot_block": resolved_block,
            },
        )
        LOGGER.info(
            "Page %s: wrote %s accounts (cursor=%s, snapshot_block=%s)",
            pages_completed,
            written,
            last_id,
            resolved_block,
        )
        notify_progress(
            progress_callback,
            {
                "stage": "healthy",
                "pages_completed": pages_completed,
                "pages_this_run": pages_this_run,
                "max_pages": max_pages,
                "written": written,
                "total_written": total_written,
                "cursor": last_id,
                "snapshot_block": resolved_block,
            },
        )
        if sleep_seconds:
            time.sleep(sleep_seconds)

    LOGGER.info("Healthy extraction finished; wrote %s new accounts", total_written)
    notify_progress(
        progress_callback,
        {
            "stage": "healthy",
            "done": True,
            "total_written": total_written,
            "pages_completed": pages_completed,
        },
    )
    return total_written


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    snapshot_block = _parse_snapshot_block(args.snapshot_block)
    if snapshot_block is None:
        LOGGER.info("Live mode: snapshotting accounts at the latest indexed subgraph block")
    else:
        LOGGER.info("Historical mode: snapshotting accounts at block %s", snapshot_block)

    with GraphClient() as client:
        client.preflight()
        extract_healthy_accounts(
            client=client,
            output_path=Path(args.output),
            checkpoint_dir=Path(args.checkpoint_dir),
            page_size=args.page_size,
            max_pages=args.max_pages,
            snapshot_block=snapshot_block,
            resume=args.resume,
            overwrite=args.overwrite,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
