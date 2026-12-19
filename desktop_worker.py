"""Background modeling worker with live progress events and cancellation."""

from __future__ import annotations

import json
import multiprocessing
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from demo_dataset import DEMO_DEFAULT_ROWS, DEMO_DEFAULT_SEED, generate_demo_dataset
from desktop_launcher import default_artifacts_dir
from pipeline import run_live_pipeline, run_modeling
from predict import load_artifacts
from train_model import ModelingCancelled, TrainConfig, TrainingResult
from ui_helpers import validate_training_frame

ProgressEvent = dict[str, Any]
ProgressCallback = Callable[[ProgressEvent], None]
MP_CONTEXT = multiprocessing.get_context("spawn")


@dataclass
class ModelingRequest:
    """Inputs collected by the desktop UI before a modeling run."""

    data_source: str = "demo"
    csv_path: str | None = None
    graph_api_key: str | None = None
    live_max_pages: int = 5
    demo_rows: int = DEMO_DEFAULT_ROWS
    demo_seed: int = DEMO_DEFAULT_SEED
    split_strategy: str = "temporal"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    false_negative_cost: float = 5.0
    false_positive_cost: float = 1.0
    calibrate: bool = True
    search_preset: str = "fast"
    random_state: int = 42
    artifacts_dir: Path = field(default_factory=default_artifacts_dir)

    def train_config(self) -> TrainConfig:
        return TrainConfig(
            split_strategy=self.split_strategy,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            false_negative_cost=self.false_negative_cost,
            false_positive_cost=self.false_positive_cost,
            calibrate=self.calibrate,
            search_preset=self.search_preset,
            random_state=self.random_state,
        )


def load_request_dataset(
    request: ModelingRequest,
    emit: ProgressCallback,
    cancelled: Callable[[], bool],
) -> pd.DataFrame:
    emit({"stage": "load", "message": "Chargement des données", "progress": 0.04})
    if cancelled():
        raise ModelingCancelled("Modeling cancelled")
    if request.data_source == "csv":
        if not request.csv_path:
            raise ValueError("Choisissez un fichier CSV avant de modéliser.")
        frame = pd.read_csv(request.csv_path)
        emit(
            {
                "stage": "load",
                "done": True,
                "message": f"CSV chargé ({len(frame)} lignes)",
                "progress": 0.08,
            }
        )
        return frame
    if request.data_source == "live":
        emit(
            {
                "stage": "live",
                "message": "Extraction The Graph et feature engineering",
                "progress": 0.06,
            }
        )
        return run_live_pipeline(
            api_key=request.graph_api_key,
            max_pages=request.live_max_pages,
            progress_callback=emit,
        )
    frame = generate_demo_dataset(n_rows=request.demo_rows, seed=request.demo_seed)
    emit(
        {
            "stage": "load",
            "done": True,
            "message": (
                f"Jeu de démonstration généré ({len(frame)} comptes, seed {request.demo_seed})"
            ),
            "progress": 0.08,
        }
    )
    return frame


def execute_modeling_request(
    request: ModelingRequest,
    emit: ProgressCallback,
    cancelled: Callable[[], bool],
) -> TrainingResult:
    frame = load_request_dataset(request, emit, cancelled)
    errors = validate_training_frame(frame)
    if errors:
        raise ValueError(" ".join(errors))
    emit(
        {
            "stage": "features",
            "message": "Jeu de données prêt pour l'ingénierie des variables",
            "progress": 0.10,
            "rows": int(len(frame)),
        }
    )
    return run_modeling(
        frame,
        artifacts_dir=request.artifacts_dir,
        config=request.train_config(),
        progress_callback=emit,
        cancel_check=cancelled,
    )


def _process_main(
    request: ModelingRequest,
    progress_path: str,
    result_path: str,
    cancel_path: str,
    started_at: float,
) -> None:
    progress_file = Path(progress_path)
    result_file = Path(result_path)
    cancel_file = Path(cancel_path)

    def emit(payload: ProgressEvent) -> None:
        event = dict(payload)
        event.pop("result", None)
        event["elapsed_seconds"] = round(time.time() - started_at, 2)
        with progress_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=str) + "\n")
            handle.flush()

    def cancelled() -> bool:
        return cancel_file.exists()

    try:
        result = execute_modeling_request(request, emit, cancelled)
        result_file.write_text(
            json.dumps(
                {
                    "ok": True,
                    "artifacts_dir": str(request.artifacts_dir),
                    "metadata": result.metadata,
                    "diagnostics": result.diagnostics,
                    "predictions": result.test_predictions.to_dict(orient="list"),
                },
                default=str,
            ),
            encoding="utf-8",
        )
        emit(
            {
                "stage": "complete",
                "message": "Modélisation terminée",
                "progress": 1.0,
            }
        )
    except ModelingCancelled:
        result_file.write_text(json.dumps({"ok": False, "error": "cancelled"}), encoding="utf-8")
        emit({"stage": "cancelled", "message": "Modélisation annulée", "progress": 0.0})
    except Exception as error:  # noqa: BLE001 - worker must surface any failure to the UI
        result_file.write_text(json.dumps({"ok": False, "error": str(error)}), encoding="utf-8")
        emit({"stage": "error", "message": str(error)})


class ModelingWorker:
    """Run modeling in a child process so the desktop UI stays responsive."""

    def __init__(self) -> None:
        self._thread: Any = None
        self.result: TrainingResult | None = None
        self.error: str | None = None
        self.started_at: float | None = None
        self._progress_path: Path | None = None
        self._result_path: Path | None = None
        self._cancel_path: Path | None = None
        self._progress_offset = 0
        self._pending_events: list[ProgressEvent] = []

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, request: ModelingRequest) -> None:
        if self.running:
            raise RuntimeError("A modeling run is already in progress")
        self.result = None
        self.error = None
        self.started_at = time.time()
        run_dir = Path(request.artifacts_dir) / ".desktop_run"
        run_dir.mkdir(parents=True, exist_ok=True)
        self._progress_path = run_dir / "progress.jsonl"
        self._result_path = run_dir / "result.json"
        self._cancel_path = run_dir / "cancel.flag"
        self._progress_path.write_text("", encoding="utf-8")
        if self._result_path.exists():
            self._result_path.unlink()
        if self._cancel_path.exists():
            self._cancel_path.unlink()
        self._progress_offset = 0
        self._pending_events = []
        self._thread = MP_CONTEXT.Process(
            target=_process_main,
            args=(
                request,
                str(self._progress_path),
                str(self._result_path),
                str(self._cancel_path),
                self.started_at,
            ),
            name="modeling-worker",
            daemon=True,
        )
        self._thread.start()

    def cancel(self) -> None:
        if self._cancel_path is not None:
            self._cancel_path.write_text("cancel\n", encoding="utf-8")
        self._pending_events.append({"stage": "cancelling", "message": "Arrêt demandé..."})

    def cancelled(self) -> bool:
        return self._cancel_path is not None and self._cancel_path.exists()

    def poll_event(self) -> ProgressEvent | None:
        if self._pending_events:
            return self._pending_events.pop(0)
        if self._progress_path is None or not self._progress_path.exists():
            return None
        with self._progress_path.open("r", encoding="utf-8") as handle:
            handle.seek(self._progress_offset)
            line = handle.readline()
            self._progress_offset = handle.tell()
        if not line:
            return None
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def collect_result(self) -> None:
        if self.running or self.result is not None or self.error is not None:
            return
        if self._result_path is None or not self._result_path.exists():
            return
        try:
            payload = json.loads(self._result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if payload.get("ok"):
            artifacts_dir = Path(payload["artifacts_dir"])
            model, calibrator, metadata = load_artifacts(artifacts_dir)
            self.result = TrainingResult(
                model=model,
                calibrator=calibrator,
                metadata=metadata or payload["metadata"],
                test_predictions=pd.DataFrame(payload["predictions"]),
                diagnostics=payload["diagnostics"],
            )
        else:
            self.error = str(payload.get("error") or "unknown_error")

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)
        for _ in range(40):
            self.collect_result()
            if self.result is not None or self.error is not None:
                break
            time.sleep(0.05)


def run_modeling_sync(
    request: ModelingRequest | None = None,
    progress_callback: ProgressCallback | None = None,
) -> TrainingResult:
    """Run one modeling job on the current thread. Used by --smoke and tests."""
    resolved = request or ModelingRequest()

    def emit(payload: ProgressEvent) -> None:
        if progress_callback is not None:
            progress_callback(payload)

    return execute_modeling_request(resolved, emit, lambda: False)
