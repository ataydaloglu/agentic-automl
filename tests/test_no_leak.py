"""The agent must never see which dataset it works on.

For every dataset, run every tool (including bad calls that produce errors)
and check that no output contains the dataset name, its OpenML name, original
column names, original class labels or data paths.
"""
import json
import re

import pytest

from automl_agent.data import get_spec, list_datasets, load_dataset, prepare_task_data
from automl_agent.data.loader import _fetch
from automl_agent.tools import dispatch, make_context, schemas_for

MIN_LEN = 3  # shorter column names (e.g. "V1", "x") cannot be checked meaningfully


def _secrets(name: str) -> set[str]:
    spec = get_spec(name)
    X, _ = _fetch(spec)
    ds = load_dataset(name)
    from sklearn.datasets import fetch_openml
    from automl_agent.config import DATA_RAW
    openml_name = fetch_openml(data_id=spec.openml_id, data_home=str(DATA_RAW), parser="auto").details["name"]
    words = {name, name.replace("_", " "), name.replace("_", "-"), openml_name, "openml", "data/raw", "data\\\\raw"}
    words |= {p for p in re.split(r"[_\- ]", name) if len(p) >= 5}  # e.g. "telescope", "housing"
    words |= {str(c) for c in X.columns}
    words |= set(ds.class_names or [])
    return {w.lower() for w in words if len(w) >= MIN_LEN and not w.isdigit()}


def _all_outputs(name: str) -> str:
    data = prepare_task_data(name)
    ctx = make_context(data, max_runs=2)
    first_model = "knn"
    calls = [("profile_dataset", {}), ("list_models", {}), ("get_budget", {}),
             ("train_model", {"model": first_model}),
             ("train_model", {"model": "nonexistent", "params": {}}),
             ("train_model", {"model": first_model, "params": {"bad_param": 1}}),
             ("get_history", {}), ("finish", {"run_id": 99}), ("finish", {}), ("unknown_tool", {})]
    texts = [dispatch(ctx, n, a) for n, a in calls]
    texts.append(json.dumps(schemas_for(ctx)))
    return "\n".join(texts).lower()


@pytest.mark.parametrize("name", list_datasets())
def test_no_identity_leak(name):
    out = _all_outputs(name)
    # whole-word match, so "fault" does not match inside "default"
    leaked = sorted(w for w in _secrets(name) if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", out))
    assert not leaked, f"{name}: tool output leaks {leaked}"
