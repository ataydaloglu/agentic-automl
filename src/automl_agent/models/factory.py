"""Build an estimator from a validated (model name, params) config.

Missing parameters get their catalog defaults. Call tools.validation first:
this module assumes the config is valid.
"""
from typing import Any

from sklearn.base import BaseEstimator

from automl_agent.models.catalog import model_spec
from automl_agent.models.search_space import default_params


def full_params(task: str, name: str, params: dict[str, Any]) -> dict[str, Any]:
    return {**default_params(task, name), **params}


def build_estimator(task: str, name: str, params: dict[str, Any], seed: int = 0) -> BaseEstimator:
    spec = model_spec(task, name)
    kwargs = {**spec.fixed, **full_params(task, name, params)}
    if spec.seeded:
        kwargs["random_state"] = seed
    if spec.parallel:
        kwargs["n_jobs"] = -1
    return spec.estimator(**kwargs)
