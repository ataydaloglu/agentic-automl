"""Run CV on the training split; return mean/std train and validation scores and fit time."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_validate

from automl_agent.data.splits import cv_splitter
from automl_agent.evaluation.metrics import NEGATED, scorers


@dataclass
class CVResult:
    val_mean: dict[str, float] = field(default_factory=dict)
    val_std: dict[str, float] = field(default_factory=dict)
    train_mean: dict[str, float] = field(default_factory=dict)
    train_std: dict[str, float] = field(default_factory=dict)
    fit_time: float = 0.0


def run_cv(pipeline: BaseEstimator, X: pd.DataFrame, y: pd.Series, task: str,
           n_splits: int = 5, seed: int = 0) -> CVResult:
    scoring = scorers(task)
    out = cross_validate(pipeline, X, y, cv=cv_splitter(task, n_splits, seed),
                         scoring=scoring, return_train_score=True, n_jobs=1)
    res = CVResult(fit_time=float(np.sum(out["fit_time"])))
    for name in scoring:
        sign = -1.0 if name in NEGATED else 1.0
        res.val_mean[name] = float(sign * np.mean(out[f"test_{name}"]))
        res.val_std[name] = float(np.std(out[f"test_{name}"]))
        res.train_mean[name] = float(sign * np.mean(out[f"train_{name}"]))
        res.train_std[name] = float(np.std(out[f"train_{name}"]))
    return res
