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
    class_names: list[str] | None = field(repr=False, default=None)   # label of class i (classification)
    target_mean: float = field(repr=False, default=0.0)                 # y_original = y * std + mean (regression)
    target_std: float = field(repr=False, default=1.0)
    target_name: str = field(repr=False, default="target")             # original target column name


def task_data_from_frame(X: pd.DataFrame, y: pd.Series, task: str, seed: int = 0, test_size: float = 0.2,
                         name: str = "", class_names: list[str] | None = None) -> TaskData:
    """Split, anonymize and (regression) standardize a feature table with an encoded target."""
    target_name = str(y.name) if y.name is not None else "target"
    X_tr, X_te, y_tr, y_te = holdout_split(X, y, task, test_size, seed)
    X_tr, X_te, cmap = anonymize_columns(X_tr, X_te, seed)
    mean, std = 0.0, 1.0
    if task == "regression":
        mean, std = float(y_tr.mean()), float(y_tr.std()) or 1.0
        y_tr, y_te = standardize_target(y_tr, y_te)
    else:
        y_tr, y_te = y_tr.rename("target"), y_te.rename("target")
    return TaskData(task, X_tr, y_tr, X_te, y_te, seed, dataset_name=name, column_map=cmap,
                    class_names=class_names, target_mean=mean, target_std=std, target_name=target_name)


def prepare_task_data(name: str, seed: int = 0, test_size: float = 0.2) -> TaskData:
    ds = load_dataset(name, seed=seed)
    return task_data_from_frame(ds.X, ds.y, ds.spec.task, seed, test_size, name, ds.class_names)
