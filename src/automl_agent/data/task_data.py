"""Build the anonymous train/test data the agent, the baselines and the reference all use.

`TaskData` is safe to show to the agent. `dataset_name` and `column_map` are for
the harness only (logging, scoring) and must never appear in tool output.
"""
from dataclasses import dataclass, field

import pandas as pd

from automl_agent.data.anonymize import ColumnMap, anonymize_columns, standardize_target
from automl_agent.data.loader import load_dataset
from automl_agent.data.splits import holdout_split


@dataclass
class TaskData:
    task: str
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    seed: int
    # harness-only fields (never shown to the agent)
    dataset_name: str = field(repr=False, default="")
    column_map: ColumnMap | None = field(repr=False, default=None)


def prepare_task_data(name: str, seed: int = 0, test_size: float = 0.2) -> TaskData:
    ds = load_dataset(name, seed=seed)
    task = ds.spec.task
    X_tr, X_te, y_tr, y_te = holdout_split(ds.X, ds.y, task, test_size, seed)
    X_tr, X_te, cmap = anonymize_columns(X_tr, X_te, seed)
    if task == "regression":
        y_tr, y_te = standardize_target(y_tr, y_te)
    else:
        y_tr, y_te = y_tr.rename("target"), y_te.rename("target")
    return TaskData(task, X_tr, y_tr, X_te, y_te, seed, dataset_name=name, column_map=cmap)
