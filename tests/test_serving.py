"""Saved model bundle: original names in, original labels/units out; CSV loading and row parsing."""
import numpy as np
import pandas as pd
import pytest

from automl_agent.data.csv_loader import load_csv
from automl_agent.data.task_data import task_data_from_frame
from automl_agent.models.factory import build_estimator
from automl_agent.preprocessing.pipeline import with_preprocessing
from automl_agent.serving import ModelBundle, load_bundle, original_test_table, parse_row, score_report


def _frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"height": rng.normal(170, 10, n), "weight": rng.normal(70, 8, n),
                      "city": rng.choice(["a", "b"], n)})
    return X


def _bundle(task):
    X = _frame()
    if task == "classification":
        y = pd.Series((X["height"] > 170).astype(int), name="tall")
        classes = ["short", "tall"]
    else:
        y = pd.Series(X["height"] * 2 + 5.0, name="price")
        classes = None
    data = task_data_from_frame(X, y, task, seed=0, name="toy", class_names=classes)
    model = "ridge" if task == "regression" else "logistic_regression"
    pipe = with_preprocessing(data.X_train, build_estimator(task, model, {}, 0), task)
    pipe.fit(data.X_train, data.y_train)
    return ModelBundle.from_task(pipe, data, model=model), data


def test_classification_bundle_speaks_original_labels(tmp_path):
    b, data = _bundle("classification")
    assert b.target_name == "tall" and set(b.feature_names) == {"height", "weight", "city"}
    assert all(c.startswith("f") for c in data.X_train.columns)  # the agent's view stays anonymous
    X, y = original_test_table(data, b)
    assert set(y) <= {"short", "tall"} and set(b.predict(X)) <= {"short", "tall"}
    loaded = load_bundle(b.save(tmp_path / "model.joblib"))
    assert (loaded.predict(X) == b.predict(X)).all()
    assert score_report(loaded, data)["accuracy"] > 0.9
    assert list(b.predict_proba(X.head(2)).columns) == ["short", "tall"]


def test_regression_bundle_returns_original_units():
    b, data = _bundle("regression")
    X, y = original_test_table(data, b)
    assert np.allclose(y, X["height"] * 2 + 5.0)  # target decoded back to original units
    rep = score_report(b, data)
    assert rep["r2"] > 0.99 and rep["mae"] < 1.0
    # column order does not matter, extra columns ignored, a missing column is imputed
    shuffled = X[["city", "weight", "height"]].assign(extra=1)
    assert np.allclose(b.predict(shuffled), b.predict(X))
    _, missing = b.to_model_input(X[["height"]])
    assert set(missing) == {"weight", "city"} and np.isfinite(b.predict(X[["height"]])).all()


def test_parse_row_and_csv_loader(tmp_path):
    assert parse_row("height=180, city=b").iloc[0].to_dict() == {"height": 180.0, "city": "b"}
    assert parse_row('{"height": 180}').iloc[0]["height"] == 180
    with pytest.raises(ValueError):
        parse_row("height")
    path = tmp_path / "d.csv"
    _frame(20).assign(label=["x", "y"] * 10).to_csv(path, index=False)
    X, y, classes = load_csv(path, "label", "classification")
    assert classes == ["x", "y"] and list(X.columns) == ["height", "weight", "city"] and set(y) == {0, 1}
    with pytest.raises(ValueError):
        load_csv(path, "nope", "classification")


def test_user_csv_defaults_and_folder(tmp_path):
    from automl_agent.data.csv_loader import find_csv, guess_task, read_user_csv
    assert guess_task(pd.Series(["a", "b", "a"])) == "classification"
    assert guess_task(pd.Series([0, 1, 2, 1])) == "classification"
    assert guess_task(pd.Series([1.5, 2.25, 3.0])) == "regression"
    assert guess_task(pd.Series(range(100))) == "regression"
    with pytest.raises(ValueError):
        find_csv(tmp_path)  # empty folder
    path = tmp_path / "mine.csv"
    _frame(30).assign(label=["x", "y", "z"] * 10).to_csv(path, index=False)
    assert find_csv(tmp_path) == path
    u = read_user_csv(find_csv(tmp_path))
    assert u.target == "label" and u.task == "classification" and u.classes == ["x", "y", "z"] and len(u.notes) == 2
    u = read_user_csv(path, target="height")
    assert u.task == "regression" and "label" in u.X.columns
