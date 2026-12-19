"""Extract pre-liquidation Aave account snapshots from liquidation events."""

from __future__ import annotations

import argparse
import logging
import time
from collections import defaultdict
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
    DEFAULT_LIQUIDATED_OUTPUT,
    DEFAULT_PAGE_SIZE,
    DEFAULT_POSITION_PAGE_SIZE,
    MAX_PAGE_SIZE,
    SLEEP_BETWEEN_PAGES_SECONDS,
)
from extract import (
    ProgressCallback,
    enrich_account_snapshot,
    fetch_remaining_positions,
    notify_progress,
)
from graph_client import GraphClient
from logging_config import configure_logging
from queries import ACCOUNTS_AT_BLOCK_QUERY, LIQUIDATION_EVENTS_QUERY

LOGGER = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract liquidation events and snapshot each liquidatee at "
            "blockNumber-1 so features represent pre-liquidation state."
        )
    )
    parser.add_argument("--output", default=DEFAULT_LIQUIDATED_OUTPUT)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--keep-all-events",
        action="store_true",
        help="Keep every liquidation event instead of the first event per account.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _clamp_page_size(page_size: int) -> int:
    if page_size < 1:
        raise ValueError("--page-size must be >= 1")
    return min(page_size, MAX_PAGE_SIZE)


def next_liquidation_cursor(events: list[dict[str, Any]], last_id: str) -> str:
    """Advance pagination with the liquidation event id, never the account id."""
    if not events:
        return last_id
    event_id = events[-1].get("id")
    if not event_id:
        raise ValueError("Liquidation event is missing id; cannot advance cursor")
    return str(event_id)


def snapshot_block_for_event(event: dict[str, Any]) -> int:
    block_number = int(event["blockNumber"])
    if block_number <= 1:
        raise ValueError(f"Liquidation block {block_number} has no prior block")
    return block_number - 1


def fetch_liquidation_page(
    client: GraphClient,
    last_id: str,
    page_size: int,
) -> list[dict[str, Any]]:
    data = client.execute(
        LIQUIDATION_EVENTS_QUERY,
        {"lastId": last_id, "pageSize": page_size},
    )
    return list(data.get("liquidates") or [])


def fetch_accounts_at_block(
    client: GraphClient,
    account_ids: list[str],
    snapshot_block: int,
) -> dict[str, dict[str, Any]]:
    if not account_ids:
        return {}
    data = client.execute(
        ACCOUNTS_AT_BLOCK_QUERY,
        {
            "ids": account_ids,
            "pageSize": min(len(account_ids), MAX_PAGE_SIZE),
            "positionFirst": DEFAULT_POSITION_PAGE_SIZE,
            "block": snapshot_block,
        },
    )
    accounts = {}
    for account in data.get("accounts") or []:
        account_id = str(account["id"])
        account["positions"] = fetch_remaining_positions(
            client,
            account_id=account_id,
            existing_positions=list(account.get("positions") or []),
            snapshot_block=snapshot_block,
        )
        accounts[account_id] = account
    return accounts


def materialize_pre_liquidation_records(
    client: GraphClient,
    events: list[dict[str, Any]],
    seen_sample_ids: set[str],
    seen_accounts: set[str],
    keep_all_events: bool,
) -> list[dict[str, Any]]:
    pending_by_block: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        liquidatee = event.get("liquidatee") or {}
        account_id = liquidatee.get("id")
        if not account_id:
            LOGGER.warning("Skipping liquidation %s with missing liquidatee", event.get("id"))
            continue
        sample_id = str(event["id"]) if keep_all_events else str(account_id)
        if sample_id in seen_sample_ids:
            continue
        if not keep_all_events and str(account_id) in seen_accounts:
            continue
        pending_by_block[snapshot_block_for_event(event)].append(event)

    records: list[dict[str, Any]] = []
    for snapshot_block, block_events in pending_by_block.items():
        account_ids = []
        for event in block_events:
            account_id = str(event["liquidatee"]["id"])
            if account_id not in account_ids:
                account_ids.append(account_id)
        accounts = fetch_accounts_at_block(client, account_ids, snapshot_block)
        for event in block_events:
            account_id = str(event["liquidatee"]["id"])
            sample_id = str(event["id"]) if keep_all_events else account_id
            if sample_id in seen_sample_ids:
                continue
            account = accounts.get(account_id)
            if account is None:
                LOGGER.warning(
                    "Account %s missing at pre-liquidation block %s",
                    account_id,
                    snapshot_block,
                )
                continue
            record = enrich_account_snapshot(
                client,
                account,
                snapshot_block=snapshot_block,
                snapshot_timestamp=int(event["timestamp"]),
                is_liquidated=1,
                extra={
                    "id": account_id,
                    "sample_id": sample_id,
                    "sample_source": "liquidated",
                    "liquidation_event_id": event["id"],
                    "liquidation_tx_hash": event.get("hash"),
                    "liquidation_block": int(event["blockNumber"]),
                    "liquidation_timestamp": int(event["timestamp"]),
                },
            )
            records.append(record)
            seen_sample_ids.add(sample_id)
            seen_accounts.add(account_id)
    return records


def extract_liquidated_accounts(
    client: GraphClient,
    output_path: Path,
    checkpoint_dir: Path,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int | None = None,
    resume: bool = True,
    overwrite: bool = False,
    keep_all_events: bool = False,
    sleep_seconds: float = SLEEP_BETWEEN_PAGES_SECONDS,
    progress_callback: ProgressCallback | None = None,
) -> int:
    page_size = _clamp_page_size(page_size)
    ckpt_path = checkpoint_path(checkpoint_dir, "extract_liquidated")

    if overwrite:
        reset_output(output_path)
        if ckpt_path.exists():
            ckpt_path.unlink()

    checkpoint = load_checkpoint(ckpt_path) if resume and not overwrite else {}
    last_id = str(checkpoint.get("last_id") or "")
    pages_completed = int(checkpoint.get("pages_completed") or 0)
    id_field = "sample_id" if keep_all_events else "id"
    seen_sample_ids = load_seen_ids(output_path, id_field=id_field) if resume else set()
    seen_accounts = load_seen_ids(output_path, id_field="id") if resume else set()

    LOGGER.info(
        "Starting pre-liquidation extraction to %s (keep_all_events=%s)",
        output_path,
        keep_all_events,
    )
    if last_id:
        LOGGER.info("Resuming from liquidation event last_id=%s", last_id)

    total_written = 0
    pages_this_run = 0
    while True:
        if max_pages is not None and pages_this_run >= max_pages:
            LOGGER.info("Reached --max-pages=%s; stopping", max_pages)
            break

        events = fetch_liquidation_page(client, last_id, page_size)
        if not events:
            LOGGER.info("No more liquidation events; extraction complete")
            break

        new_last_id = next_liquidation_cursor(events, last_id)
        if new_last_id == last_id:
            LOGGER.error("Non-advancing liquidation cursor at %s", last_id)
            break

        records = materialize_pre_liquidation_records(
            client,
            events,
            seen_sample_ids=seen_sample_ids,
            seen_accounts=seen_accounts,
            keep_all_events=keep_all_events,
        )
        written = append_jsonl(records, output_path)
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
                "keep_all_events": keep_all_events,
            },
        )
        LOGGER.info(
            "Page %s: fetched %s events, wrote %s snapshots (event_cursor=%s)",
            pages_completed,
            len(events),
            written,
            last_id,
        )
        notify_progress(
            progress_callback,
            {
                "stage": "liquidated",
                "pages_completed": pages_completed,
                "pages_this_run": pages_this_run,
                "max_pages": max_pages,
                "written": written,
                "total_written": total_written,
                "cursor": last_id,
                "events": len(events),
            },
        )
        if sleep_seconds:
            time.sleep(sleep_seconds)

    LOGGER.info("Liquidated extraction finished; wrote %s snapshots", total_written)
    notify_progress(
        progress_callback,
        {
            "stage": "liquidated",
            "done": True,
            "total_written": total_written,
            "pages_completed": pages_completed,
        },
    )
    return total_written


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    LOGGER.info(
        "Live Graph workflow: paginate liquidates, then time-travel each "
        "liquidatee to blockNumber-1 before writing features."
    )
    with GraphClient() as client:
        client.preflight()
        extract_liquidated_accounts(
            client=client,
            output_path=Path(args.output),
            checkpoint_dir=Path(args.checkpoint_dir),
            page_size=args.page_size,
            max_pages=args.max_pages,
            resume=args.resume,
            overwrite=args.overwrite,
            keep_all_events=args.keep_all_events,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
