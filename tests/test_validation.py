"""Tests for tool argument validation."""
import pytest

from automl_agent.tools.validation import validate_config


def test_valid_config_fills_defaults():
    r = validate_config("classification", "random_forest", {"n_estimators": 300})
    assert r.ok and r.params == {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1,
                                 "max_features": "sqrt"}


def test_no_params_means_defaults():
    r = validate_config("regression", "ridge", None)
    assert r.ok and r.params == {"alpha": 1.0, "fit_intercept": True}


@pytest.mark.parametrize("raw,expected", [("None", None), ("null", None), (None, None), ("10", 10), (10.0, 10)])
def test_lenient_formatting(raw, expected):
    r = validate_config("classification", "random_forest", {"max_depth": raw})
    assert r.ok and r.params["max_depth"] == expected


def test_model_name_normalized():
    assert validate_config("classification", "Random-Forest").model == "random_forest"


def test_unknown_model_lists_allowed():
    r = validate_config("classification", "svm_rbf", {})
    assert not r.ok and "Allowed models" in r.errors[0] and "xgboost" in r.errors[0]


def test_regression_model_not_allowed_for_classification():
    assert not validate_config("classification", "ridge").ok


def test_unknown_param_lists_allowed():
    r = validate_config("classification", "xgboost", {"gamma": 1})
    assert not r.ok and "Allowed parameters" in r.errors[0]


def test_value_outside_list():
    r = validate_config("classification", "random_forest", {"n_estimators": 250})
    assert not r.ok and "Choose one of [100, 300, 500]" in r.errors[0]


def test_bool_not_confused_with_number():
    assert not validate_config("regression", "ridge", {"fit_intercept": 1}).ok
    assert validate_config("regression", "ridge", {"fit_intercept": "true"}).params["fit_intercept"] is True


def test_all_errors_reported_together():
    r = validate_config("classification", "knn", {"n_neighbors": 4, "foo": 1})
    assert not r.ok and len(r.errors) == 2


@pytest.mark.parametrize("params", ["n_estimators=300", [1, 2], 5])
def test_params_must_be_object(params):
    r = validate_config("classification", "random_forest", params)
    assert not r.ok and "JSON object" in r.errors[0]


def test_unknown_task():
    assert not validate_config("clustering", "knn").ok
