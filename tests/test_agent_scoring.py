"""Tests for scoring the agent against the reference (uses a small fake reference)."""
import pytest

from automl_agent.evaluation.agent_scoring import correct_models, score_dataset, score_run, score_val_and_test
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


def _ref_with_test():
    val = {"xgboost": 0.90, "random_forest": 0.88, "logistic_regression": 0.60}
    test = {"xgboost": 0.85, "random_forest": 0.87, "logistic_regression": 0.55}  # best on test differs
    models = {m: {"val": {"f1_macro": {"mean": val[m], "std": 0.0}}, "test": {"f1_macro": test[m]}} for m in val}
    return Reference({"setup": {}, "datasets": {"d": {
        "primary_metric": "f1_macro", "best_model": "xgboost", "worst_model": "logistic_regression",
        "models": models}}})


def test_reference_best_and_worst_on_test_split():
    ref = _ref_with_test()
    assert ref.best("d", "test") == ("random_forest", 0.87) and ref.worst("d", "test")[0] == "logistic_regression"
    assert ref.best("d") == ("xgboost", 0.90)


def test_test_split_uses_reference_test_scores():
    ref = _ref_with_test()
    r = score_dataset(ref, "d", "random_forest", 0.86, CFG, split="test")
    assert r.split == "test" and r.best_model == "random_forest" and r.correct_model
    assert r.tier == "correct_and_top" and r.normalized == pytest.approx(31 / 32)
    v = score_dataset(ref, "d", "random_forest", 0.86, CFG, split="val")
    assert not v.correct_model and v.tier == "wrong_and_low"  # same choice, judged on val


def test_score_val_and_test_reports_both():
    out = score_val_and_test(_ref_with_test(), "d", "xgboost", 0.91, 0.80)
    assert out["val"].tier == "beat_best" and out["test"].split == "test" and out["test"].points < 1.0
    assert set(score_val_and_test(_ref_with_test(), "d", "xgboost", 0.91, None)) == {"val"}


def test_test_overrides_in_config(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("correct_model_tolerance: 0.005\ntiers:\n  wrong_but_close: 0.5\n"
                 "test:\n  correct_model_tolerance: 0.02\n  tiers:\n    wrong_but_close: 0.4\n")
    assert load_scoring_config(p).correct_model_tolerance == 0.005
    t = load_scoring_config(p, split="test")
    assert t.correct_model_tolerance == 0.02 and t.wrong_but_close == 0.4
