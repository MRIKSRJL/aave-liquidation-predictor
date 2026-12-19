"""Checkpoint and JSONL helpers for resumable extraction."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def checkpoint_path(checkpoint_dir: Path, name: str) -> Path:
    return checkpoint_dir / f"{name}.json"


def load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        LOGGER.warning("Ignoring unreadable checkpoint %s: %s", path, error)
        return {}
    if not isinstance(payload, dict):
        LOGGER.warning("Ignoring malformed checkpoint %s", path)
        return {}
    return payload


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
        handle.write("\n")
    tmp_path.replace(path)


def reset_output(path: Path) -> None:
    if path.exists():
        path.unlink()


def load_seen_ids(path: Path, id_field: str = "id") -> set[str]:
    seen: set[str] = set()
    if not path.exists():
        return seen
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            record_id = record.get(id_field)
            if record_id is not None:
                seen.add(str(record_id))
    return seen


def append_jsonl(records: Iterable[dict[str, Any]], output_path: Path) -> int:
    written = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
            written += 1
    return written
