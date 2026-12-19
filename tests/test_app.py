"""Headless Streamlit AppTest coverage for the modeling UI."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=30)


def test_app_boots_and_shows_modeling_controls() -> None:
    at = _app().run()
    assert not at.exception
    titles = [item.value for item in at.title]
    assert any("Aave Liquidation Predictor" in str(value) for value in titles)
    assert at.button(key="run_modeling")
    assert at.radio(key="data_source")


def test_one_click_demo_modeling_run_populates_results() -> None:
    at = _app().run()
    at.button(key="run_modeling").click().run(timeout=60)
    assert not at.exception
    result = at.session_state["training_result"]
    assert result is not None
    assert "pr_auc" in result.metadata["test_metrics"]
    assert result.metadata["threshold"] > 0


def test_predict_tab_scores_single_account_after_training() -> None:
    at = _app().run()
    at.button(key="run_modeling").click().run(timeout=60)
    assert not at.exception
    submit = None
    for button in at.button:
        if button.label == "Score account":
            submit = button
            break
    assert submit is not None
    submit.click().run(timeout=30)
    assert not at.exception
    labels = [item.label for item in at.metric]
    assert "Calibrated probability" in labels
