"""Load a user's CSV file as features X and an encoded target y (for the demo).

Target and task may be left out: the target is then the last column, and the task is guessed from it
(text or few distinct whole-number values -> classification, otherwise regression).
"""
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder

MAX_CLASSES = 20


@dataclass
class UserCSV:
    X: pd.DataFrame
    y: pd.Series
    classes: list[str] | None
    target: str
    task: str
    notes: list[str] = field(default_factory=list)  # what was chosen automatically, for printing


def find_csv(path: Path) -> Path:
    """A CSV file, or a folder holding exactly one CSV file (sub-folders are not searched)."""
    if path.is_file():
        return path
    if not path.is_dir():
        raise ValueError(f"{path} is neither a CSV file nor a folder")
    files = sorted(path.glob("*.csv"))
    if len(files) == 1:
        return files[0]
    if not files:
        raise ValueError(f"no .csv file in {path}: put your data there, or give a file path")
    raise ValueError(f"{len(files)} CSV files in {path}, pick one: " + ", ".join(str(p) for p in files))


def guess_task(y: pd.Series) -> str:
    v = pd.to_numeric(y, errors="coerce")
    if v.isna().any():
        return "classification"  # text labels
    whole = bool((v == v.round()).all())
    return "classification" if whole and v.nunique() <= MAX_CLASSES else "regression"


def read_user_csv(path: Path, target: str | None = None, task: str | None = None) -> UserCSV:
    df = pd.read_csv(path)
    notes = []
    if target is None:
        target = df.columns[-1]
        notes.append(f"target column not given: using the last column, '{target}'")
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not in the file. Columns: {list(df.columns)}")
    df = df.dropna(subset=[target])
    if task is None:
        task = guess_task(df[target])
        notes.append(f"task not given: '{target}' has {df[target].nunique()} distinct values, so {task}")
    X, y = df.drop(columns=[target]), df[target]
    if task == "classification":
        enc = LabelEncoder()
        y = pd.Series(enc.fit_transform(y.astype(str)), name=target, index=X.index)
        return UserCSV(X, y, [str(c) for c in enc.classes_], target, task, notes)
    return UserCSV(X, pd.to_numeric(y, errors="raise").astype(float), None, target, task, notes)


def load_csv(path: Path, target: str, task: str) -> tuple[pd.DataFrame, pd.Series, list[str] | None]:
    u = read_user_csv(path, target, task)
    return u.X, u.y, u.classes
