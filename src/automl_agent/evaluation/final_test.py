"""Refit the chosen config on all training data and score it once on the held-out test set."""
from sklearn.base import BaseEstimator
from sklearn.metrics import get_scorer

from automl_agent.data.task_data import TaskData
from automl_agent.evaluation.metrics import NEGATED, scorers


def score_on_test(pipeline: BaseEstimator, data: TaskData) -> dict[str, float]:
    pipeline.fit(data.X_train, data.y_train)
    out = {}
    for name, scorer_name in scorers(data.task).items():
        value = get_scorer(scorer_name)(pipeline, data.X_test, data.y_test)
        out[name] = float(-value if name in NEGATED else value)
    return out
