"""Load a dataset by name into features X and target y.

Downloads from OpenML are cached under data/raw. Classification targets are
encoded as integers 0..k-1 so every model (including XGBoost) accepts them.
Uploaded files will be supported later.
"""
from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder

from automl_agent.config import DATA_RAW
from automl_agent.data.registry import DatasetSpec, get_spec
from automl_agent.data.sampling import subsample


@dataclass
class Dataset:
    spec: DatasetSpec
    X: pd.DataFrame
    y: pd.Series
    class_names: list[str] | None = None


def _fetch(spec: DatasetSpec) -> tuple[pd.DataFrame, pd.Series]:
    bunch = fetch_openml(data_id=spec.openml_id, as_frame=True, data_home=str(DATA_RAW), parser="auto")
    return bunch.data.copy(), bunch.target.copy()


def load_dataset(name: str, seed: int = 0) -> Dataset:
    spec = get_spec(name)
    X, y = _fetch(spec)
    class_names = None
    if spec.task == "classification":
        enc = LabelEncoder()
        y = pd.Series(enc.fit_transform(y.astype(str)), name=y.name)
        class_names = [str(c) for c in enc.classes_]
    else:
        y = y.astype(float)
    X, y = subsample(X, y, spec.max_rows, stratify=spec.task == "classification", seed=seed)
    return Dataset(spec=spec, X=X, y=y, class_names=class_names)
