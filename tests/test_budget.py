"""Tests for budget enforcement and run history."""
import pytest

from automl_agent.runs import Budget, History, RunRecord


def test_budget_counts_down_and_stops():
    b = Budget(2)
    b.spend(); b.spend()
    assert b.exhausted and b.remaining == 0
    with pytest.raises(RuntimeError):
        b.spend()


def test_history_best_and_curve():
    h = History()
    h.add(RunRecord(1, "knn", {}, val_score=0.7, val_std=0.01, train_score=0.8))
    h.add(RunRecord(2, "svm", {}, error="bad"))
    h.add(RunRecord(3, "xgboost", {}, val_score=0.9, val_std=0.02, train_score=1.0))
    h.add(RunRecord(4, "knn", {}, val_score=0.8, val_std=0.01, train_score=0.85))
    assert h.best().run_id == 3
    assert h.best_so_far_curve() == [0.7, 0.7, 0.9, 0.9]
    assert h.best_per_model() == {"xgboost": 0.9, "knn": 0.8}
    assert h.summary(last=2)["recent_runs"][0]["run_id"] == 3
