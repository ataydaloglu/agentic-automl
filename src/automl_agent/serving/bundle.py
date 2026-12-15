"""A saved model that predicts in the user's terms: original column names in, original labels/units out.

The fitted pipeline works on anonymous columns (f0..fN), integer class ids and a
standardized regression target. The bundle keeps the mappings back (harness side
only; the agent never sees them) and is saved with joblib as model.joblib.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from automl_agent.data.task_data import TaskData


@dataclass
class ModelBundle:
    pipeline: Any
    task: str
    columns: dict[str, str]                  # anonymous name -> original column name, in model order
    numeric: list[str]                       # original names of numeric columns
    class_names: list[str] | None = None
    target_mean: float = 0.0
    target_std: float = 1.0
    target_name: str = "target"
    info: dict[str, Any] = field(default_factory=dict)  # model, params, scores, dataset, run folder
    display_order: list[str] | None = None   # original column order of the user's table

    @classmethod
    def from_task(cls, pipeline: Any, data: TaskData, **info: Any) -> "ModelBundle":
        columns = dict(data.column_map.anonymous_to_original)
        numeric = [columns[c] for c in data.X_train.columns if pd.api.types.is_numeric_dtype(data.X_train[c])]
        return cls(pipeline, data.task, columns, numeric, data.class_names, data.target_mean, data.target_std,
                   data.target_name, info, data.column_map.original_order)

    @property
    def feature_names(self) -> list[str]:
        return list(self.display_order or self.columns.values())

    def to_model_input(self, X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Original-named table -> anonymous table. Missing columns become NaN (imputed); returns them too."""
        missing = [c for c in self.feature_names if c not in X.columns]
        X = X.reindex(columns=self.feature_names)
        for c in self.numeric:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        return X.rename(columns={o: a for a, o in self.columns.items()}), missing

    def decode(self, y_model: np.ndarray) -> np.ndarray:
        """Model output -> original labels (classification) or original units (regression)."""
        y_model = np.asarray(y_model)
        if self.task == "classification":
            names = self.class_names or [str(i) for i in range(int(y_model.max()) + 1)]
            return np.array([names[int(i)] for i in y_model], dtype=object)
        return y_model * self.target_std + self.target_mean

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xa, _ = self.to_model_input(X)
        return self.decode(self.pipeline.predict(Xa))

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame | None:
        """Class probabilities with original class names as columns, or None if the model has none."""
        if self.task != "classification":
            return None
        Xa, _ = self.to_model_input(X)
        try:
            p = self.pipeline.predict_proba(Xa)
        except (AttributeError, NotImplementedError):
            return None
        return pd.DataFrame(p, columns=self.decode(np.arange(p.shape[1])), index=X.index)

    def save(self, path: Path) -> Path:
        joblib.dump(self, path)
        return path


def load_bundle(path: Path) -> ModelBundle:
    return joblib.load(path)


def original_test_table(data: TaskData, bundle: ModelBundle) -> tuple[pd.DataFrame, np.ndarray]:
    """The held-out test rows with original column names, and their true values in original terms."""
    X = data.X_test.rename(columns=bundle.columns)[bundle.feature_names]
    return X, bundle.decode(data.y_test.to_numpy())
