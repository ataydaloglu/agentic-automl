"""Tests for the agent tools on a real (small) dataset."""
import json

import pytest

from automl_agent.data import prepare_task_data
from automl_agent.tools import call_tool, dispatch, make_context, schemas_for


@pytest.fixture(scope="module")
def sonar():
    return prepare_task_data("sonar", seed=0)


@pytest.fixture
def ctx(sonar):
    return make_context(sonar, max_runs=2)


def test_data_is_anonymous(sonar):
    assert list(sonar.X_train.columns) == [f"f{i}" for i in range(60)]
    assert sonar.y_train.name == "target" and set(sonar.y_train.unique()) == {0, 1}
    assert len(sonar.X_test) == 42  # 20% held out


def test_profile(ctx):
    out = call_tool(ctx, "profile_dataset")
    p = out["profile"]
    assert out["status"] == "ok" and out["metric"] == "f1_macro"
    assert p["n_features"] == 60 and p["target"]["n_classes"] == 2


def test_train_success_and_budget(ctx):
    out = call_tool(ctx, "train_model", {"model": "knn", "params": {"n_neighbors": 3}})
    assert out["status"] == "ok" and out["budget_used"] and out["runs_remaining"] == 1
    assert 0 <= out["val_score"] <= 1 and out["overfit_gap"] == pytest.approx(out["train_score"] - out["val_score"],
                                                                               abs=1e-3)


def test_invalid_request_is_free(ctx):
    out = call_tool(ctx, "train_model", {"model": "knn", "params": {"n_neighbors": 4}})
    assert out["status"] == "error" and out["budget_used"] is False and "Choose one of" in out["error"]
    assert ctx.budget.used == 0


def test_cache_hit_is_free(ctx):
    a = call_tool(ctx, "train_model", {"model": "knn"})
    b = call_tool(ctx, "train_model", {"model": "knn", "params": {"n_neighbors": 5}})  # same config
    assert not a["cached"] and b["cached"] and b["val_score"] == a["val_score"] and ctx.budget.used == 1


def test_budget_exhausted(ctx):
    call_tool(ctx, "train_model", {"model": "knn"})
    call_tool(ctx, "train_model", {"model": "logistic_regression"})
    out = call_tool(ctx, "train_model", {"model": "svm"})
    assert out["status"] == "error" and "finish" in out["error"]


def test_finish_once(ctx):
    assert call_tool(ctx, "finish")["status"] == "error"  # nothing trained yet
    call_tool(ctx, "train_model", {"model": "knn"})
    out = call_tool(ctx, "finish", {"run_id": 1})
    assert out["status"] == "ok" and 0 <= out["test_score"] <= 1 and ctx.final["model"] == "knn"
    assert call_tool(ctx, "finish")["status"] == "error"
    assert call_tool(ctx, "train_model", {"model": "svm"})["status"] == "error"


def test_history_and_budget_tools(ctx):
    call_tool(ctx, "train_model", {"model": "knn"})
    h = call_tool(ctx, "get_history")
    assert h["best_run"]["model"] == "knn" and h["n_runs"] == 1
    assert call_tool(ctx, "get_budget")["remaining"] == 1


@pytest.mark.parametrize("name,args", [("nope", {}), ("train_model", "knn"), ("train_model", {"modell": "knn"}),
                                       ("finish", {"run_id": "abc"})])
def test_bad_calls_return_errors(ctx, name, args):
    assert json.loads(dispatch(ctx, name, args))["status"] == "error"


def test_schemas_list_task_models(ctx):
    names = [s["function"]["name"] for s in schemas_for(ctx)]
    assert names == ["profile_dataset", "list_models", "train_model", "get_history", "get_budget", "finish"]
    train = schemas_for(ctx)[2]["function"]["parameters"]["properties"]["model"]["enum"]
    assert "ridge" not in train and "logistic_regression" in train


def test_regression_target_standardized():
    d = prepare_task_data("yacht_hydrodynamics")
    assert abs(d.y_train.mean()) < 1e-9 and abs(d.y_train.std() - 1) < 1e-9
