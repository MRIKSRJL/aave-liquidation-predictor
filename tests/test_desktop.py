"""Desktop launcher, worker progress, and packaging helper tests."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path

import pytest

from demo_dataset import generate_demo_dataset
from desktop_launcher import (
    app_root,
    default_artifacts_dir,
    icon_path,
    shortcut_target,
    smoke_requested,
)
from desktop_worker import ModelingRequest, ModelingWorker, run_modeling_sync
from train_model import ModelingCancelled, train_from_frame


def test_launcher_paths_resolve() -> None:
    root = app_root()
    assert (root / "desktop_app.py").exists()
    assert default_artifacts_dir() == root / "artifacts"
    target, arguments = shortcut_target()
    assert target.exists() or target.name in {"python", "python3", "pythonw.exe"}
    assert "desktop_app.py" in arguments or target.name.endswith(".exe")
    assert smoke_requested(["--smoke"]) is True
    assert smoke_requested([]) is False


def test_training_progress_callback_streams_iterations() -> None:
    events: list[dict] = []
    frame = generate_demo_dataset(n_rows=80, seed=3)
    result = train_from_frame(
        frame,
        artifacts_dir=None,
        progress_callback=events.append,
    )
    stages = {event.get("stage") for event in events}
    assert {"features", "split", "training", "calibration", "evaluation", "done"} <= stages
    assert any(event.get("iteration") for event in events if event.get("stage") == "training")
    assert result.metadata["threshold"] > 0


def test_training_can_be_cancelled() -> None:
    frame = generate_demo_dataset(n_rows=80, seed=4)
    state = {"count": 0}

    def cancel_after_a_few_events() -> bool:
        state["count"] += 1
        return state["count"] > 8

    try:
        train_from_frame(
            frame,
            artifacts_dir=None,
            progress_callback=lambda _event: None,
            cancel_check=cancel_after_a_few_events,
        )
    except ModelingCancelled:
        cancelled = True
    else:
        cancelled = False
    assert cancelled is True


def test_worker_runs_demo_modeling_in_background(tmp_path: Path) -> None:
    worker = ModelingWorker()
    worker.start(
        ModelingRequest(
            data_source="demo",
            demo_rows=80,
            search_preset="fast",
            artifacts_dir=tmp_path / "artifacts",
        )
    )
    worker.join(timeout=30)
    assert worker.running is False
    assert worker.error is None
    assert worker.result is not None
    stages = []
    event = worker.poll_event()
    while event is not None:
        stages.append(event.get("stage"))
        event = worker.poll_event()
    assert "load" in stages
    assert "complete" in stages


def test_sync_smoke_modeling(tmp_path: Path) -> None:
    result = run_modeling_sync(
        ModelingRequest(
            data_source="demo",
            demo_rows=80,
            search_preset="fast",
            artifacts_dir=tmp_path / "artifacts",
        )
    )
    assert "pr_auc" in result.metadata["test_metrics"]


def test_packaging_files_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "installer" / "aave_predictor.spec").exists()
    assert (root / "installer" / "build_windows.ps1").exists()
    assert (root / "Creer_raccourci_Bureau.bat").exists()
    assert (root / "Creer_raccourci_Bureau.ps1").exists()
    assert (root / ".github" / "workflows" / "windows-exe.yml").exists()
    icon = icon_path()
    if not icon.exists():
        from installer.make_icon import build_icon

        build_icon()
    assert icon_path().exists()


def _desktop_app():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display is not available")
    root.withdraw()
    from desktop_ui import DesktopApp

    return root, DesktopApp(root)


def test_desktop_window_has_modeliser_button() -> None:
    root, app = _desktop_app()
    assert app.model_button["text"] == "Modéliser"
    root.destroy()


def test_desktop_fresh_demo_draw_uses_distinct_seeds() -> None:
    root, app = _desktop_app()
    try:
        assert app.random_draw_var.get() is True
        assert str(app.seed_entry["state"]) == "disabled"
        first = app._request_from_form()
        second = app._request_from_form()
        assert first.data_source == "demo"
        assert first.demo_seed != second.demo_seed
        assert first.random_state == first.demo_seed
        assert second.random_state == second.demo_seed
        left = generate_demo_dataset(n_rows=80, seed=first.demo_seed)
        right = generate_demo_dataset(n_rows=80, seed=second.demo_seed)
        assert not left.equals(right)
    finally:
        root.destroy()


def test_desktop_fixed_seed_demo_runs_are_deterministic() -> None:
    root, app = _desktop_app()
    try:
        app.random_draw_var.set(False)
        app._sync_seed_controls()
        app.seed_var.set("42")
        assert str(app.seed_entry["state"]) == "normal"
        first = app._request_from_form()
        second = app._request_from_form()
        assert first.demo_seed == second.demo_seed == 42
        assert first.random_state == second.random_state == 42
        left = generate_demo_dataset(n_rows=80, seed=first.demo_seed)
        right = generate_demo_dataset(n_rows=80, seed=second.demo_seed)
        assert left.equals(right)
    finally:
        root.destroy()


def test_consecutive_demo_modeling_runs_follow_seed_mode(tmp_path: Path) -> None:
    fresh_left = run_modeling_sync(
        ModelingRequest(
            data_source="demo",
            demo_rows=80,
            demo_seed=101,
            random_state=101,
            search_preset="fast",
            artifacts_dir=tmp_path / "fresh_left",
        )
    )
    fresh_right = run_modeling_sync(
        ModelingRequest(
            data_source="demo",
            demo_rows=80,
            demo_seed=202,
            random_state=202,
            search_preset="fast",
            artifacts_dir=tmp_path / "fresh_right",
        )
    )
    assert fresh_left.metadata["test_metrics"] != fresh_right.metadata["test_metrics"] or (
        not fresh_left.test_predictions.equals(fresh_right.test_predictions)
    )

    fixed_left = run_modeling_sync(
        ModelingRequest(
            data_source="demo",
            demo_rows=80,
            demo_seed=42,
            random_state=42,
            search_preset="fast",
            artifacts_dir=tmp_path / "fixed_left",
        )
    )
    fixed_right = run_modeling_sync(
        ModelingRequest(
            data_source="demo",
            demo_rows=80,
            demo_seed=42,
            random_state=42,
            search_preset="fast",
            artifacts_dir=tmp_path / "fixed_right",
        )
    )
    assert fixed_left.metadata["test_metrics"] == fixed_right.metadata["test_metrics"]
    assert fixed_left.test_predictions.equals(fixed_right.test_predictions)
