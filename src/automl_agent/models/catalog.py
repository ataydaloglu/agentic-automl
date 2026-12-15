"""Allowed models per task type (classification, regression; clustering later).

Each model has an estimator class, fixed settings the agent cannot change
(seed, n_jobs, iteration limits) and a one-line description for the prompt.
Tunable parameters live in search_space.py.
"""
from dataclasses import dataclass, field
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

from automl_agent.models.search_space import SEARCH_SPACES


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: type[BaseEstimator]
    description: str
    fixed: dict[str, Any] = field(default_factory=dict)
    seeded: bool = True      # pass random_state=seed
    parallel: bool = False   # pass n_jobs=-1


CATALOG: dict[str, dict[str, ModelSpec]] = {
    "classification": {m.name: m for m in [
        ModelSpec("logistic_regression", LogisticRegression, "linear model; fast baseline",
                  fixed={"max_iter": 2000}, seeded=False),
        ModelSpec("knn", KNeighborsClassifier, "nearest neighbors; good for low-dimensional smooth data",
                  seeded=False),
        ModelSpec("svm", SVC, "RBF-kernel SVM; strong on small, scaled data", fixed={"kernel": "rbf"}),
        ModelSpec("random_forest", RandomForestClassifier, "bagged trees; robust default", parallel=True),
        ModelSpec("extra_trees", ExtraTreesClassifier, "randomized trees; fast, low variance", parallel=True),
        ModelSpec("hist_gradient_boosting", HistGradientBoostingClassifier, "fast gradient boosting"),
        ModelSpec("xgboost", XGBClassifier, "gradient boosting; often best on tabular data",
                  fixed={"verbosity": 0}, parallel=True),
    ]},
    "regression": {m.name: m for m in [
        ModelSpec("ridge", Ridge, "linear model with L2 penalty; fast baseline", seeded=False),
        ModelSpec("knn", KNeighborsRegressor, "nearest neighbors; good for low-dimensional smooth data",
                  seeded=False),
        ModelSpec("svm", SVR, "RBF-kernel support vector regression", fixed={"kernel": "rbf"}, seeded=False),
        ModelSpec("random_forest", RandomForestRegressor, "bagged trees; robust default", parallel=True),
        ModelSpec("extra_trees", ExtraTreesRegressor, "randomized trees; fast, low variance", parallel=True),
        ModelSpec("hist_gradient_boosting", HistGradientBoostingRegressor, "fast gradient boosting"),
        ModelSpec("xgboost", XGBRegressor, "gradient boosting; often best on tabular data",
                  fixed={"verbosity": 0}, parallel=True),
    ]},
}

assert all(CATALOG[t].keys() == SEARCH_SPACES[t].keys() for t in CATALOG), "catalog and search space differ"


def tasks() -> list[str]:
    return list(CATALOG)


def model_names(task: str) -> list[str]:
    return list(CATALOG[task])


def model_spec(task: str, name: str) -> ModelSpec:
    return CATALOG[task][name]


def default_model(task: str, name: str, seed: int = 0) -> BaseEstimator:
    """The model with catalog (= library) defaults."""
    from automl_agent.models.factory import build_estimator
    return build_estimator(task, name, {}, seed)
