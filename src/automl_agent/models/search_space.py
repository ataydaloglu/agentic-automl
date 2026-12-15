"""Allowed parameter names and values for each model in the catalog.

Every model exposes 2-4 important parameters. Each parameter has a short list
of allowed values; the default is always in the list and equals the library
default, so "catalog defaults" = "library defaults" (what the reference used).
"""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParamSpec:
    name: str
    values: tuple[Any, ...]
    default: Any
    description: str

    def __post_init__(self):
        if self.default not in self.values:
            raise ValueError(f"default {self.default!r} of {self.name} is not in its allowed values")


Space = dict[str, ParamSpec]


def _space(*specs: ParamSpec) -> Space:
    if not 2 <= len(specs) <= 4:
        raise ValueError("each model must expose 2-4 parameters")
    return {s.name: s for s in specs}


# shared pieces
# scikit-learn 1.10 replaced LogisticRegression's C with alpha (alpha = 1/C)
_LOGREG_ALPHA = ParamSpec("alpha", (0.01, 0.1, 1.0, 10.0, 100.0), 1.0,
                          "regularization strength; higher = simpler model")
_CLASS_WEIGHT = ParamSpec("class_weight", (None, "balanced"), None, "'balanced' reweights rare classes")
_KNN = (
    ParamSpec("n_neighbors", (3, 5, 11, 21, 41), 5, "number of neighbors"),
    ParamSpec("weights", ("uniform", "distance"), "uniform", "'distance' gives closer neighbors more weight"),
    ParamSpec("p", (1, 2), 2, "distance: 1 = Manhattan, 2 = Euclidean"),
)
_SVM_C = ParamSpec("C", (0.1, 1.0, 10.0, 100.0), 1.0, "higher = fits training data more closely")
_GAMMA = ParamSpec("gamma", ("scale", 0.001, 0.01, 0.1, 1.0), "scale", "RBF kernel width; higher = more complex")


def _forest(max_features_default: Any) -> tuple[ParamSpec, ...]:
    return (
        ParamSpec("n_estimators", (100, 300, 500), 100, "number of trees"),
        ParamSpec("max_depth", (None, 5, 10, 20), None, "maximum tree depth; None = unlimited"),
        ParamSpec("min_samples_leaf", (1, 2, 5, 10), 1, "minimum samples per leaf; higher = smoother"),
        ParamSpec("max_features", ("sqrt", "log2", 0.5, 1.0), max_features_default,
                  "features tried per split (fraction or rule)"),
    )


_HGB = (
    ParamSpec("learning_rate", (0.01, 0.05, 0.1, 0.2), 0.1, "step size of each boosting round"),
    ParamSpec("max_iter", (100, 300, 500), 100, "number of boosting rounds"),
    ParamSpec("max_leaf_nodes", (15, 31, 63), 31, "maximum leaves per tree"),
    ParamSpec("l2_regularization", (0.0, 0.1, 1.0, 10.0), 0.0, "L2 penalty on leaf values"),
)
_XGB = (
    ParamSpec("n_estimators", (100, 300, 500), 100, "number of boosting rounds"),
    ParamSpec("learning_rate", (0.01, 0.05, 0.1, 0.3), 0.3, "step size of each boosting round"),
    ParamSpec("max_depth", (3, 6, 10), 6, "maximum tree depth"),
    ParamSpec("subsample", (0.5, 0.8, 1.0), 1.0, "fraction of rows used per tree"),
)

SEARCH_SPACES: dict[str, dict[str, Space]] = {
    "classification": {
        "logistic_regression": _space(_LOGREG_ALPHA, _CLASS_WEIGHT),
        "knn": _space(*_KNN),
        "svm": _space(_SVM_C, _GAMMA, _CLASS_WEIGHT),
        "random_forest": _space(*_forest("sqrt")),
        "extra_trees": _space(*_forest("sqrt")),
        "hist_gradient_boosting": _space(*_HGB),
        "xgboost": _space(*_XGB),
    },
    "regression": {
        "ridge": _space(
            ParamSpec("alpha", (0.01, 0.1, 1.0, 10.0, 100.0), 1.0, "regularization strength; higher = simpler"),
            ParamSpec("fit_intercept", (True, False), True, "learn a constant offset"),
        ),
        "knn": _space(*_KNN),
        "svm": _space(_SVM_C, _GAMMA,
                      ParamSpec("epsilon", (0.01, 0.1, 0.5, 1.0), 0.1, "width of the no-penalty tube")),
        "random_forest": _space(*_forest(1.0)),
        "extra_trees": _space(*_forest(1.0)),
        "hist_gradient_boosting": _space(*_HGB),
        "xgboost": _space(*_XGB),
    },
}


def _widen(spaces: dict[str, dict[str, Space]], wide: dict[str, tuple]) -> dict[str, dict[str, Space]]:
    """Same params and defaults, more (and more extreme) allowed values. Unlisted params keep their values."""
    return {task: {model: {n: ParamSpec(n, wide.get(f"{model}.{n}", wide.get(n, p.values)), p.default, p.description)
                           for n, p in sp.items()} for model, sp in models.items()}
            for task, models in spaces.items()}


# "wide" space for the hard-setting experiment: poor settings are allowed, so the choice of params matters.
# Defaults are unchanged (library defaults), so the reference stays valid.
_WIDE_VALUES = {
    "logistic_regression.alpha": (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0),
    "ridge.alpha": (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0),
    "n_neighbors": (1, 2, 3, 5, 11, 21, 41, 101),
    "C": (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
    "gamma": ("scale", 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
    "epsilon": (0.001, 0.01, 0.1, 0.5, 1.0, 2.0),
    "random_forest.n_estimators": (5, 10, 50, 100, 300, 500),
    "extra_trees.n_estimators": (5, 10, 50, 100, 300, 500),
    "max_depth": (None, 1, 2, 3, 5, 10, 20, 30),
    "min_samples_leaf": (1, 2, 5, 10, 20, 50, 100),
    "max_features": ("sqrt", "log2", 0.1, 0.25, 0.5, 1.0),
    "hist_gradient_boosting.learning_rate": (0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0),
    "max_iter": (10, 30, 100, 300, 500),
    "max_leaf_nodes": (2, 3, 7, 15, 31, 63, 127),
    "l2_regularization": (0.0, 0.1, 1.0, 10.0, 100.0),
    "xgboost.n_estimators": (5, 10, 50, 100, 300, 500),
    "xgboost.learning_rate": (0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0),
    "xgboost.max_depth": (1, 2, 3, 6, 10, 15),
    "subsample": (0.3, 0.5, 0.8, 1.0),
}
SPACES: dict[str, dict[str, dict[str, Space]]] = {"default": SEARCH_SPACES,
                                                   "wide": _widen(SEARCH_SPACES, _WIDE_VALUES)}
_active = "default"


def use_space(name: str) -> None:
    """Select the search space for this process ("default" or "wide"). Validation, the catalog
    shown to the agent and random search all read the active one."""
    global _active
    if name not in SPACES:
        raise ValueError(f"unknown search space {name!r}; choose from {list(SPACES)}")
    _active = name


def active_space() -> str:
    return _active


def space(task: str, model: str) -> Space:
    return SPACES[_active][task][model]


def default_params(task: str, model: str) -> dict[str, Any]:
    return {name: p.default for name, p in space(task, model).items()}


def grid_size(task: str, model: str) -> int:
    n = 1
    for p in space(task, model).values():
        n *= len(p.values)
    return n
