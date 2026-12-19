"""Streamlit interface for Aave liquidation-risk modeling and scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import pandas as pd
import streamlit as st

from config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DATASET_OUTPUT,
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST,
    RANDOM_STATE,
    load_graph_api_key,
)
from demo_dataset import (
    DEMO_DEFAULT_ROWS,
    DEMO_DEFAULT_SEED,
    generate_demo_dataset,
    resolve_demo_run_seed,
)
from pipeline import run_live_pipeline, run_modeling
from train_model import TrainConfig
from ui_helpers import (
    artifacts_available,
    artifacts_zip_bytes,
    build_account_frame,
    close_figure,
    dataset_summary,
    default_account_values,
    discover_local_datasets,
    figure_calibration,
    figure_confusion_matrix,
    figure_cost_curve,
    figure_feature_importance,
    figure_precision_recall,
    kpi_cards,
    load_scoring_bundle,
    persist_training_result,
    predictions_csv_bytes,
    risk_indicators,
    risk_verdict,
    score_feature_frame,
    validate_training_frame,
)

APP_TITLE = "Aave Liquidation Predictor"
DATA_SOURCE_DEMO = "Demo dataset"
DATA_SOURCE_UPLOAD = "Upload CSV"
DATA_SOURCE_LOCAL = "Local dataset"


def _init_state() -> None:
    defaults = {
        "dataset": None,
        "dataset_label": "",
        "training_result": None,
        "live_dataset_path": None,
        "live_log": [],
        "used_demo_seed": DEMO_DEFAULT_SEED,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    pending_seed = st.session_state.pop("pending_demo_seed", None)
    if pending_seed is not None:
        st.session_state.demo_seed = int(pending_seed)
    if st.session_state.dataset is None:
        _load_demo_dataset(DEMO_DEFAULT_ROWS, DEMO_DEFAULT_SEED)


def _format_pct(value: float) -> str:
    if value != value:
        return "n/a"
    return f"{value:.3f}"


def _load_demo_dataset(n_rows: int, seed: int) -> pd.DataFrame:
    frame = generate_demo_dataset(n_rows=n_rows, seed=seed)
    st.session_state.dataset = frame
    st.session_state.dataset_label = f"Demo dataset ({len(frame)} rows, seed {seed})"
    return frame


def _read_uploaded_csv(uploaded: Any) -> pd.DataFrame:
    return pd.read_csv(uploaded)


def _render_dataset_preview(frame: pd.DataFrame) -> None:
    summary = dataset_summary(frame)
    cols = st.columns(4)
    cols[0].metric("Rows", f"{summary['rows']:,}")
    cols[1].metric("Liquidations", f"{summary['positives']:,}")
    cols[2].metric("Positive rate", f"{summary['positive_rate']:.1%}")
    cols[3].metric("Timestamps", "Yes" if summary["has_timestamps"] else "No")
    st.dataframe(frame.head(25), use_container_width=True, hide_index=True)


def _modeling_controls() -> TrainConfig:
    with st.expander("Modeling controls", expanded=False):
        split_label = st.radio(
            "Split strategy",
            options=["Chronological", "Stratified"],
            index=0,
            horizontal=True,
            help=(
                "Chronological uses snapshot timestamps when they exist. "
                "Stratified keeps class balance across train, validation, and test."
            ),
            key="split_strategy",
        )
        ratio_cols = st.columns(3)
        train_ratio = ratio_cols[0].slider("Train ratio", 0.50, 0.85, 0.70, 0.05, key="train_ratio")
        val_ratio = ratio_cols[1].slider(
            "Validation ratio", 0.05, 0.30, 0.15, 0.05, key="val_ratio"
        )
        test_ratio = round(1.0 - train_ratio - val_ratio, 2)
        ratio_cols[2].metric("Test ratio", f"{test_ratio:.2f}")
        cost_cols = st.columns(2)
        fn_cost = cost_cols[0].number_input(
            "False-negative cost",
            min_value=0.0,
            value=float(FALSE_NEGATIVE_COST),
            step=0.5,
            key="fn_cost",
        )
        fp_cost = cost_cols[1].number_input(
            "False-positive cost",
            min_value=0.0,
            value=float(FALSE_POSITIVE_COST),
            step=0.5,
            key="fp_cost",
        )
        option_cols = st.columns(3)
        calibrate = option_cols[0].checkbox(
            "Calibrate probabilities",
            value=True,
            key="calibrate",
        )
        search_preset = option_cols[1].selectbox(
            "Hyperparameter search",
            options=["fast", "full"],
            index=1,
            key="search_preset",
        )
        seed = option_cols[2].number_input(
            "Random seed",
            min_value=0,
            value=int(RANDOM_STATE),
            step=1,
            key="random_seed",
        )
    if test_ratio <= 0:
        st.warning("Train and validation ratios leave no room for a test split.")
        test_ratio = 0.05
    return TrainConfig(
        split_strategy="temporal" if split_label == "Chronological" else "stratified",
        train_ratio=float(train_ratio),
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
        false_negative_cost=float(fn_cost),
        false_positive_cost=float(fp_cost),
        calibrate=bool(calibrate),
        search_preset=str(search_preset),
        random_state=int(seed),
    )


def _render_train_tab() -> None:
    st.subheader("Launch a modeling run")
    st.caption(
        "Keep the demo dataset selected and click Run modeling. "
        "No Graph API key is required for the demo path."
    )
    source = st.radio(
        "Data source",
        options=[DATA_SOURCE_DEMO, DATA_SOURCE_UPLOAD, DATA_SOURCE_LOCAL],
        horizontal=True,
        key="data_source",
    )

    frame: pd.DataFrame | None = st.session_state.dataset
    if source == DATA_SOURCE_DEMO:
        demo_cols = st.columns(2)
        n_rows = demo_cols[0].number_input(
            "Demo rows",
            min_value=80,
            max_value=5000,
            value=DEMO_DEFAULT_ROWS,
            step=50,
            key="demo_rows",
        )
        fresh_demo_draw = st.checkbox(
            "New random draw on each run",
            value=True,
            key="fresh_demo_draw",
            help=(
                "When enabled, Run modeling draws a new demo seed so each click "
                "builds a fresh synthetic dataset. Uncheck to reuse the seed below."
            ),
        )
        demo_seed = demo_cols[1].number_input(
            "Demo seed",
            min_value=0,
            value=DEMO_DEFAULT_SEED,
            step=1,
            key="demo_seed",
            disabled=bool(fresh_demo_draw),
        )
        if st.button("Load demo dataset", key="load_demo"):
            frame = _load_demo_dataset(int(n_rows), int(demo_seed))
            st.session_state.used_demo_seed = int(demo_seed)
        elif frame is None or not str(st.session_state.dataset_label).startswith("Demo"):
            frame = _load_demo_dataset(int(n_rows), int(demo_seed))
            st.session_state.used_demo_seed = int(demo_seed)
    elif source == DATA_SOURCE_UPLOAD:
        uploaded = st.file_uploader("Features CSV", type=["csv"], key="feature_upload")
        if uploaded is not None:
            frame = _read_uploaded_csv(uploaded)
            st.session_state.dataset = frame
            st.session_state.dataset_label = f"Uploaded file ({uploaded.name})"
    else:
        local_files = discover_local_datasets(Path.cwd())
        if not local_files:
            st.info(
                "No local feature CSV found in the working directory. "
                "Generate the demo dataset or run the live pipeline first."
            )
            frame = None
        else:
            labels = [path.name for path in local_files]
            selected = st.selectbox("Local dataset", options=labels, key="local_dataset")
            selected_path = local_files[labels.index(selected)]
            frame = pd.read_csv(selected_path)
            st.session_state.dataset = frame
            st.session_state.dataset_label = f"Local file ({selected_path.name})"

    if frame is not None:
        st.markdown(f"**Active dataset:** {st.session_state.dataset_label}")
        _render_dataset_preview(frame)
        errors = validate_training_frame(frame)
        for error in errors:
            st.error(error)
    else:
        errors = ["Load a dataset before training."]

    config = _modeling_controls()
    run_disabled = bool(errors) or config.test_ratio <= 0
    if st.button("Run modeling", type="primary", key="run_modeling", disabled=run_disabled):
        assert frame is not None
        used_seed = int(config.random_state)
        if source == DATA_SOURCE_DEMO:
            fresh_draw = bool(st.session_state.get("fresh_demo_draw", True))
            used_seed = resolve_demo_run_seed(
                fresh_draw=fresh_draw,
                fixed_seed=int(st.session_state.get("demo_seed", DEMO_DEFAULT_SEED)),
            )
            demo_rows = int(st.session_state.get("demo_rows", DEMO_DEFAULT_ROWS))
            frame = _load_demo_dataset(demo_rows, used_seed)
            st.session_state.used_demo_seed = used_seed
            st.session_state.pending_demo_seed = used_seed
            if fresh_draw:
                config = TrainConfig(
                    split_strategy=config.split_strategy,
                    train_ratio=config.train_ratio,
                    val_ratio=config.val_ratio,
                    test_ratio=config.test_ratio,
                    false_negative_cost=config.false_negative_cost,
                    false_positive_cost=config.false_positive_cost,
                    calibrate=config.calibrate,
                    search_preset=config.search_preset,
                    random_state=used_seed,
                )
        with st.spinner("Training, calibrating, and evaluating the model..."):
            try:
                result = run_modeling(
                    frame,
                    artifacts_dir=DEFAULT_ARTIFACTS_DIR,
                    config=config,
                )
            except Exception as error:
                st.error(f"Modeling failed: {error}")
                return
        st.session_state.training_result = result
        st.success(
            "Modeling finished. Open the Results tab to inspect metrics, "
            f"or the Predict tab to score accounts. Seed used: {used_seed}."
        )


def _active_result() -> Any:
    return st.session_state.get("training_result")


def _render_results_tab() -> None:
    st.subheader("Results and diagnostics")
    result = _active_result()
    if result is None:
        st.info("Run modeling first to populate metrics, curves, and exports.")
        return

    cards = kpi_cards(result.metadata)
    row1 = st.columns(4)
    row1[0].metric("PR-AUC", _format_pct(cards["pr_auc"]))
    row1[1].metric("ROC-AUC", _format_pct(cards["roc_auc"]))
    row1[2].metric("Optimal threshold", f"{cards['threshold']:.2f}")
    row1[3].metric("Split", str(cards["split"]))
    row2 = st.columns(4)
    row2[0].metric("Precision", _format_pct(cards["precision"]))
    row2[1].metric("Recall", _format_pct(cards["recall"]))
    row2[2].metric("F1", _format_pct(cards["f1"]))
    row2[3].metric("Test business cost", f"{cards['business_cost']:.1f}")
    row3 = st.columns(2)
    row3[0].metric("Always-negative baseline cost", f"{cards['always_negative_cost']:.1f}")
    row3[1].metric("Always-positive baseline cost", f"{cards['always_positive_cost']:.1f}")
    train_config = result.metadata.get("train_config") or {}
    used_seed = st.session_state.get("used_demo_seed", train_config.get("random_state"))
    if used_seed is not None:
        st.caption(f"Seed used for this run: {used_seed}")
    st.caption("The decision threshold is selected strictly on validation business cost.")

    chart_left, chart_right = st.columns(2)
    figures = [
        figure_precision_recall(result.diagnostics),
        figure_cost_curve(result.diagnostics, cards["threshold"]),
        figure_confusion_matrix(result.metadata),
        figure_feature_importance(result.diagnostics),
        figure_calibration(result.diagnostics),
    ]
    chart_left.pyplot(figures[0], use_container_width=True)
    chart_right.pyplot(figures[1], use_container_width=True)
    chart_left.pyplot(figures[2], use_container_width=True)
    chart_right.pyplot(figures[3], use_container_width=True)
    chart_left.pyplot(figures[4], use_container_width=True)
    for figure in figures:
        close_figure(figure)

    st.markdown("**Test predictions**")
    st.dataframe(result.test_predictions.head(50), use_container_width=True, hide_index=True)

    export_cols = st.columns(3)
    export_cols[0].download_button(
        "Download test predictions",
        data=predictions_csv_bytes(result.test_predictions),
        file_name="test_predictions.csv",
        mime="text/csv",
        key="download_predictions",
    )
    artifacts_dir = Path(DEFAULT_ARTIFACTS_DIR)
    if artifacts_available(artifacts_dir):
        export_cols[1].download_button(
            "Download model artifacts",
            data=artifacts_zip_bytes(artifacts_dir),
            file_name="model_artifacts.zip",
            mime="application/zip",
            key="download_artifacts",
        )
    if export_cols[2].button("Save artifacts to disk", key="save_artifacts"):
        persist_training_result(result, artifacts_dir)
        st.success(f"Saved model artifacts to {artifacts_dir}/")


def _resolve_scoring_model() -> tuple[Any, Any, dict[str, Any], str] | None:
    source = st.radio(
        "Model source",
        options=["In-session trained model", "Saved artifacts on disk"],
        horizontal=True,
        key="score_model_source",
    )
    if source == "In-session trained model":
        result = _active_result()
        if result is None:
            st.info("Train a model in this session, or switch to saved artifacts.")
            return None
        return result.model, result.calibrator, result.metadata, "session"
    artifacts_dir = Path(
        st.text_input("Artifacts directory", value=str(DEFAULT_ARTIFACTS_DIR), key="artifacts_dir")
    )
    if not artifacts_available(artifacts_dir):
        st.warning(f"No saved artifacts found in {artifacts_dir}.")
        return None
    model, calibrator, metadata = load_scoring_bundle(artifacts_dir)
    return model, calibrator, metadata, "disk"


def _render_predict_tab() -> None:
    st.subheader("Prediction and risk simulator")
    bundle = _resolve_scoring_model()
    if bundle is None:
        return
    model, calibrator, metadata, _source = bundle
    default_threshold = float(metadata["threshold"])
    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=default_threshold,
        step=0.01,
        key="score_threshold",
        help="Defaults to the threshold selected on validation during training.",
    )

    single_tab, batch_tab = st.tabs(["Single account", "Batch CSV"])
    with single_tab:
        defaults = default_account_values()
        with st.form("single_account_form"):
            cols = st.columns(3)
            collateral = cols[0].number_input(
                "Collateral USD", min_value=0.0, value=float(defaults["total_collateral_usd"])
            )
            debt = cols[1].number_input(
                "Debt USD", min_value=0.0, value=float(defaults["total_debt_usd"])
            )
            health_factor = cols[2].number_input(
                "Health Factor", min_value=0.0, value=float(defaults["health_factor"]), step=0.01
            )
            cols = st.columns(3)
            ltv = cols[0].number_input(
                "LTV", min_value=0.0, value=float(defaults["ltv"]), step=0.01
            )
            num_lend = cols[1].number_input(
                "Lend positions", min_value=0, value=int(defaults["num_lend_positions"]), step=1
            )
            num_borrow = cols[2].number_input(
                "Borrow positions",
                min_value=0,
                value=int(defaults["num_borrow_positions"]),
                step=1,
            )
            cols = st.columns(3)
            num_debt_assets = cols[0].number_input(
                "Debt assets", min_value=0, value=int(defaults["num_debt_assets"]), step=1
            )
            debt_stable_share = cols[1].slider(
                "Debt stable share", 0.0, 1.0, float(defaults["debt_stable_share"])
            )
            collateral_volatile_share = cols[2].slider(
                "Collateral volatile share",
                0.0,
                1.0,
                float(defaults["collateral_volatile_share"]),
            )
            cols = st.columns(2)
            debt_hhi = cols[0].slider(
                "Debt concentration HHI", 0.0, 1.0, float(defaults["debt_concentration_hhi"])
            )
            collateral_hhi = cols[1].slider(
                "Collateral concentration HHI",
                0.0,
                1.0,
                float(defaults["collateral_concentration_hhi"]),
            )
            submitted = st.form_submit_button("Score account", type="primary")
        if submitted:
            account = build_account_frame(
                {
                    "total_collateral_usd": collateral,
                    "total_debt_usd": debt,
                    "health_factor": health_factor,
                    "ltv": ltv,
                    "num_lend_positions": num_lend,
                    "num_borrow_positions": num_borrow,
                    "num_debt_assets": num_debt_assets,
                    "debt_stable_share": debt_stable_share,
                    "collateral_volatile_share": collateral_volatile_share,
                    "debt_concentration_hhi": debt_hhi,
                    "collateral_concentration_hhi": collateral_hhi,
                }
            )
            scored = score_feature_frame(account, model, calibrator, threshold)
            probability = float(scored.iloc[0]["calibrated_probability"])
            verdict = risk_verdict(probability, threshold)
            metric_cols = st.columns(3)
            metric_cols[0].metric("Calibrated probability", f"{probability:.3f}")
            metric_cols[1].metric("Threshold", f"{threshold:.2f}")
            metric_cols[2].metric("Verdict", verdict)
            if probability >= threshold:
                st.error(verdict)
            else:
                st.success(verdict)
            st.markdown("**Key risk indicators**")
            for note in risk_indicators(scored.iloc[0], probability, threshold):
                st.write(f"- {note}")

    with batch_tab:
        uploaded = st.file_uploader("Accounts CSV", type=["csv"], key="batch_upload")
        if uploaded is not None:
            batch = pd.read_csv(uploaded)
            missing = [column for column in default_account_values() if column not in batch.columns]
            required_missing = [
                column
                for column in (
                    "total_collateral_usd",
                    "total_debt_usd",
                    "ltv",
                    "health_factor",
                    "is_insolvent",
                    "num_positions",
                    "num_lend_positions",
                    "num_borrow_positions",
                    "num_debt_assets",
                    "debt_stable_share",
                    "collateral_volatile_share",
                    "debt_concentration_hhi",
                    "collateral_concentration_hhi",
                )
                if column not in batch.columns
            ]
            del missing
            if required_missing:
                st.error("Batch CSV is missing: " + ", ".join(required_missing))
            elif st.button("Score batch", key="score_batch"):
                scored = score_feature_frame(batch, model, calibrator, threshold)
                st.dataframe(scored, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download scored CSV",
                    data=predictions_csv_bytes(scored),
                    file_name="scored_accounts.csv",
                    mime="text/csv",
                    key="download_scored_batch",
                )


def _render_live_tab() -> None:
    st.subheader("Live pipeline")
    st.caption(
        "Optional path: extract snapshots from The Graph, engineer features, "
        "then return to Model to train on the resulting CSV."
    )
    env_key = load_graph_api_key()
    api_key = st.text_input(
        "GRAPH_API_KEY",
        value="",
        type="password",
        help="Leave blank to use GRAPH_API_KEY from .env.",
        key="graph_api_key",
    )
    resolved_key = api_key.strip() or env_key
    control_cols = st.columns(3)
    max_pages = control_cols[0].number_input(
        "Max pages", min_value=1, max_value=500, value=5, step=1, key="live_max_pages"
    )
    page_size = control_cols[1].number_input(
        "Page size", min_value=1, max_value=1000, value=100, step=10, key="live_page_size"
    )
    snapshot_raw = control_cols[2].text_input(
        "Healthy snapshot block",
        value="latest",
        key="live_snapshot_block",
    )
    flag_cols = st.columns(3)
    resume = flag_cols[0].checkbox("Resume from checkpoint", value=True, key="live_resume")
    overwrite = flag_cols[1].checkbox(
        "Overwrite existing extracts", value=False, key="live_overwrite"
    )
    keep_all_events = flag_cols[2].checkbox(
        "Keep every liquidation event",
        value=False,
        key="live_keep_all_events",
    )
    price_source = st.selectbox(
        "Price source",
        options=["subgraph", "historical", "live"],
        index=0,
        key="live_price_source",
    )

    if st.button("Run live extraction and features", key="run_live"):
        progress = st.progress(0, text="Starting live pipeline")
        status = st.empty()
        log_lines: list[str] = []

        def on_progress(payload: dict[str, Any]) -> None:
            stage = str(payload.get("stage", "pipeline"))
            message = payload.get("message")
            if message:
                line = str(message)
            elif payload.get("done"):
                line = f"{stage} complete"
            else:
                pages = payload.get("pages_this_run") or payload.get("pages_completed")
                written = payload.get("total_written")
                line = f"{stage}: page {pages}, wrote {written} records"
            log_lines.append(line)
            status.write(line)
            max_pages_value = payload.get("max_pages") or max_pages
            pages_this_run = payload.get("pages_this_run")
            if pages_this_run and max_pages_value:
                fraction = min(0.95, float(pages_this_run) / float(max_pages_value) / 2.0)
                if stage == "liquidated":
                    fraction = min(0.95, 0.5 + fraction)
                progress.progress(fraction, text=line)

        snapshot_block = None
        if snapshot_raw.strip() and snapshot_raw.strip() != "latest":
            try:
                snapshot_block = int(snapshot_raw.strip())
            except ValueError:
                st.error("Snapshot block must be 'latest' or an integer.")
                return
        try:
            dataset = run_live_pipeline(
                api_key=resolved_key or None,
                max_pages=int(max_pages),
                page_size=int(page_size),
                snapshot_block=snapshot_block,
                resume=bool(resume),
                overwrite=bool(overwrite),
                keep_all_events=bool(keep_all_events),
                price_source=str(price_source),
                progress_callback=on_progress,
            )
        except Exception as error:
            st.error(f"Live pipeline failed: {error}")
            return
        progress.progress(1.0, text="Feature dataset ready")
        st.session_state.dataset = dataset
        st.session_state.dataset_label = f"Live pipeline ({DEFAULT_DATASET_OUTPUT})"
        st.session_state.live_dataset_path = DEFAULT_DATASET_OUTPUT
        st.session_state.live_log = log_lines
        st.success(
            f"Wrote {len(dataset)} feature rows to {DEFAULT_DATASET_OUTPUT}. "
            "Open the Model tab and choose Local dataset to train."
        )
        _render_dataset_preview(dataset)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _init_state()
    st.title(APP_TITLE)
    st.write(
        "Train a calibrated liquidation-risk model, inspect validation-safe "
        "diagnostics, and score Aave-style accounts without CLI commands."
    )

    model_tab, results_tab, predict_tab, live_tab = st.tabs(
        ["Model", "Results", "Predict", "Live pipeline"]
    )
    with model_tab:
        _render_train_tab()
    with results_tab:
        _render_results_tab()
    with predict_tab:
        _render_predict_tab()
    with live_tab:
        _render_live_tab()

    with st.sidebar:
        st.header("Session")
        if st.session_state.dataset_label:
            st.write(st.session_state.dataset_label)
        else:
            st.write("No dataset loaded yet.")
        result = _active_result()
        if result is None:
            st.write("No in-session model yet.")
        else:
            st.write(
                f"Model ready · threshold {float(result.metadata['threshold']):.2f} · "
                f"PR-AUC {float(result.metadata['test_metrics']['pr_auc']):.3f}"
            )
        if artifacts_available():
            st.write("Saved artifacts found in artifacts/.")
        st.caption("This research UI is not financial advice.")


if __name__ == "__main__":
    main()
