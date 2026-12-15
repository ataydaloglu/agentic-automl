"""Metric choice per task type and score direction.

Classification: macro F1 (main) and accuracy. Regression: R2 (main) and RMSE.
Names map to scikit-learn scorers; RMSE is negated by scikit-learn and flipped
back in cross_validation.py, so reported RMSE is positive (lower is better).
"""
SCORERS = {
    "classification": {"f1_macro": "f1_macro", "accuracy": "accuracy"},
    "regression": {"r2": "r2", "rmse": "neg_root_mean_squared_error"},
}
PRIMARY = {"classification": "f1_macro", "regression": "r2"}
NEGATED = {"rmse"}


def scorers(task: str) -> dict[str, str]:
    return SCORERS[task]


def primary_metric(task: str) -> str:
    return PRIMARY[task]
