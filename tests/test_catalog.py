"""Tests for the model catalog and search space."""
import pytest

from automl_agent.models import CATALOG, build_estimator, default_model, model_names, space
from automl_agent.tools.list_models import catalog_for_task

CASES = [(t, m) for t in CATALOG for m in model_names(t)]


@pytest.mark.parametrize("task,model", CASES)
def test_two_to_four_params(task, model):
    assert 2 <= len(space(task, model)) <= 4


@pytest.mark.parametrize("task,model", CASES)
def test_defaults_equal_library_defaults(task, model):
    """Catalog defaults must not change the library's behaviour (reference results stay valid)."""
    spec = CATALOG[task][model]
    ours = default_model(task, model).get_params()
    lib = spec.estimator(**spec.fixed).get_params()
    for name, p in space(task, model).items():
        lib_value = lib[name]
        if model == "xgboost" and lib_value is None:  # xgboost leaves these None and uses its internal default
            lib_value = {"learning_rate": 0.3, "max_depth": 6, "subsample": 1.0, "n_estimators": 100}[name]
        assert ours[name] == lib_value, f"{task}/{model}.{name}"


@pytest.mark.parametrize("task,model", CASES)
def test_every_value_builds(task, model):
    for name, p in space(task, model).items():
        for v in p.values:
            build_estimator(task, model, {name: v}, seed=0)


def test_list_models_has_all():
    out = catalog_for_task("regression")
    assert out["status"] == "ok" and set(out["models"]) == set(model_names("regression"))
    assert catalog_for_task("clustering")["status"] == "error"
