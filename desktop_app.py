"""Desktop entry point: native window, no terminal required."""

from __future__ import annotations

import multiprocessing
import sys

import matplotlib

from desktop_launcher import default_artifacts_dir, smoke_requested


def run_smoke() -> int:
    """Headless modeling smoke check used by CI and packaging validation."""
    from desktop_worker import ModelingRequest, run_modeling_sync

    artifacts_dir = default_artifacts_dir()
    request = ModelingRequest(
        data_source="demo",
        demo_rows=80,
        search_preset="fast",
        artifacts_dir=artifacts_dir,
    )
    result = run_modeling_sync(request)
    metrics = result.metadata["test_metrics"]
    print(f"smoke_ok pr_auc={metrics['pr_auc']:.4f} threshold={result.metadata['threshold']:.2f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = sys.argv[1:] if argv is None else argv
    if smoke_requested(args):
        matplotlib.use("Agg")
        return run_smoke()
    matplotlib.use("TkAgg")
    from desktop_ui import launch_desktop

    launch_desktop()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    # Spawned modeling workers re-import this file; only the main process opens the UI.
    if multiprocessing.current_process().name == "MainProcess":
        raise SystemExit(main())
