"""Test-set scores of a saved model in plain terms (original labels and units)."""
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error

from automl_agent.data.task_data import TaskData
from automl_agent.serving.bundle import ModelBundle, original_test_table


def score_report(bundle: ModelBundle, data: TaskData) -> dict[str, Any]:
    X, y_true = original_test_table(data, bundle)
    y_pred = bundle.predict(X)
    if bundle.task == "classification":
        return {"n": len(y_true), "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "n_correct": int((y_true == y_pred).sum())}
    return {"n": len(y_true), "r2": float(r2_score(y_true, y_pred)),
            "rmse": float(root_mean_squared_error(y_true, y_pred)), "mae": float(mean_absolute_error(y_true, y_pred)),
            "target_std": float(np.std(y_true))}


def report_lines(rep: dict[str, Any], task: str, target: str, ref_best: tuple[str, float] | None = None) -> list[str]:
    if task == "classification":
        lines = [f"On the test set ({rep['n']} rows): macro F1 = {rep['f1_macro']:.3f}, "
                 f"accuracy = {rep['accuracy']:.1%} ({rep['n_correct']}/{rep['n']} correct)"]
    else:
        lines = [f"On the test set ({rep['n']} rows): R² = {rep['r2']:.3f}, "
                 f"mean absolute error (MAE) = {rep['mae']:.3g}, RMSE = {rep['rmse']:.3g} "
                 f"(in units of '{target}'; the target's standard deviation is {rep['target_std']:.3g})"]
    if ref_best:
        main = rep["f1_macro" if task == "classification" else "r2"]
        lines.append(f"Compared with the reference: best default model on test is {ref_best[0]} = {ref_best[1]:.3f} "
                     f"(agent {main:.3f}, difference {main - ref_best[1]:+.3f})")
    return lines
