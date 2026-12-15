"""Hide the dataset's identity from the agent.

- columns are shuffled (seeded) and renamed f0..fN
- the target is called "target"
- class labels are integers 0..k-1 (already done by the loader)
- a regression target is standardized with the training mean/std, so no units leak

The mapping back to the original columns stays on the harness side only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ColumnMap:
    anonymous_to_original: dict[str, str]
    original_order: list[str] | None = None  # column order of the user's table (for display)


def anonymize_columns(X_train: pd.DataFrame, X_test: pd.DataFrame, seed: int = 0):
    order = np.random.default_rng(seed).permutation(X_train.shape[1])
    original = [X_train.columns[i] for i in order]
    names = [f"f{i}" for i in range(len(original))]
    rename = dict(zip(original, names))
    X_tr = X_train[original].rename(columns=rename)
    X_te = X_test[original].rename(columns=rename)
    return X_tr, X_te, ColumnMap(dict(zip(names, map(str, original))), [str(c) for c in X_train.columns])


def standardize_target(y_train: pd.Series, y_test: pd.Series):
    mean, std = float(y_train.mean()), float(y_train.std()) or 1.0
    return ((y_train - mean) / std).rename("target"), ((y_test - mean) / std).rename("target")
