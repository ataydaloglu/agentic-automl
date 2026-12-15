"""Tests for scoring the agent against the reference (uses a small fake reference)."""
import pytest

from automl_agent.evaluation.agent_scoring import correct_models, score_dataset, score_run
from automl_agent.evaluation.scoring_config import ScoringConfig, load_scoring_config
from automl_agent.reference.lookup import Reference

CFG = ScoringConfig()


def _ref():
    scores = {"xgboost": 0.90, "hist_gradient_boosting": 0.897, "random_forest": 0.88, "logistic_regression": 0.60}
    models = {m: {"val": {"f1_macro": {"mean": s, "std": 0.0}}} for m, s in scores.items()}
    return Reference({"setup": {}, "datasets": {"d": {
        "primary_metric": "f1_macro", "best_model": "xgboost", "worst_model": "logistic_regression",
        "models": models}}})


def test_correct_models_within_tolerance():
    assert correct_models(_ref(), "d", 0.005) == ["xgboost", "hist_gradient_boosting"]


def test_correct_and_top():
    r = score_dataset(_ref(), "d", "hist_gradient_boosting", 0.895, CFG)
    assert r.correct_model and r.tier == "correct_and_top" and r.points == 1.0


def test_beating_best_is_top():
    r = score_dataset(_ref(), "d", "xgboost", 0.93, CFG)
    assert r.tier == "beat_best" and r.points == 1.0


def test_wrong_model_reaching_best_gets_full_points():
    for score in (0.90, 0.95):  # equal to or above the reference best
        r = score_dataset(_ref(), "d", "random_forest", score, CFG)
        assert not r.correct_model and r.tier == "beat_best" and r.points == 1.0
    assert score_dataset(_ref(), "d", "random_forest", 0.899, CFG).points == 0.5  # just below: still close


def test_correct_but_lower():
    r = score_dataset(_ref(), "d", "xgboost", 0.85, CFG)
    assert r.tier == "correct_but_lower" and r.points == 0.75


def test_wrong_but_close():
    r = score_dataset(_ref(), "d", "random_forest", 0.88, CFG)  # normalized = 0.933
    assert not r.correct_model and r.tier == "wrong_but_close" and r.points == 0.5


def test_wrong_and_low_scaled():
    r = score_dataset(_ref(), "d", "logistic_regression", 0.75, CFG)  # normalized = 0.5
    assert r.tier == "wrong_and_low" and r.points == pytest.approx(0.125)
    assert r.normalized == pytest.approx(0.5) and r.gap_to_best == pytest.approx(-0.15)


def test_below_worst_clipped_to_zero():
    assert score_dataset(_ref(), "d", "logistic_regression", 0.40, CFG).points == 0.0


def test_score_run_table():
    df = score_run(_ref(), {"d": ("xgboost", 0.90)}, CFG)
    assert list(df["points"]) == [1.0] and "normalized" in df.columns


def test_config_file_loads():
    assert load_scoring_config() == ScoringConfig()
