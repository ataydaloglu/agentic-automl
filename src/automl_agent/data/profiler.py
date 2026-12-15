"""Summarize the (anonymous) training split for the agent.

Only uses the training data. Contains no names: features are f0..fN, the target
is "target", classes are integers.
"""
from typing import Any

import numpy as np
import pandas as pd

from automl_agent.preprocessing.column_types import split_columns


def _r(x: float, digits: int = 3) -> float:
    return round(float(x), digits)


def _target_summary(y: pd.Series, task: str) -> dict[str, Any]:
    if task == "classification":
        counts = y.value_counts(normalize=True).sort_index()
        return {"n_classes": int(counts.size),
                "class_fractions": {str(int(k)): _r(v) for k, v in counts.items()},
                "imbalance_ratio": _r(counts.max() / counts.min(), 2)}
    return {"note": "target is standardized (mean 0, std 1 on the training split)",
            "skew": _r(y.skew(), 2), "min": _r(y.min(), 2), "max": _r(y.max(), 2)}


def _feature_summary(X: pd.DataFrame) -> dict[str, Any]:
    numeric, categorical = split_columns(X)
    out: dict[str, Any] = {"numeric": len(numeric), "categorical": len(categorical)}
    if numeric:
        num = X[numeric]
        std = num.std()
        skew = num.skew().abs()
        out.update({
            "std_range": [_r(std.min(), 3), _r(std.max(), 3)],
            "very_different_scales": bool(std.max() > 100 * max(std.min(), 1e-12)),
            "highly_skewed_features": int((skew > 1).sum()),
            "low_cardinality_features": int((num.nunique() <= 10).sum()),
        })
    return out


def _correlation_summary(X: pd.DataFrame, y: pd.Series, task: str) -> dict[str, Any]:
    numeric, _ = split_columns(X)
    if not numeric:
        return {}
    num = X[numeric]
    target_corr = num.corrwith(y.astype(float)).abs().fillna(0)
    corr = num.corr().abs().to_numpy()
    upper = corr[np.triu_indices_from(corr, k=1)]
    label = "abs_corr_with_class_label" if task == "classification" else "abs_corr_with_target"
    return {
        label: {"max": _r(target_corr.max()), "mean": _r(target_corr.mean()),
                "top_features": target_corr.sort_values(ascending=False).head(3).index.tolist()},
        "feature_pairs_corr_above_0.9": int((upper > 0.9).sum()),
    }


def profile(X: pd.DataFrame, y: pd.Series, task: str) -> dict[str, Any]:
    missing = X.isna().to_numpy().mean()
    return {
        "task": task,
        "n_rows_train": int(len(X)),
        "n_features": int(X.shape[1]),
        "missing_value_fraction": _r(missing, 4),
        "target": _target_summary(y, task),
        "features": _feature_summary(X),
        "correlations": _correlation_summary(X, y, task),
    }
