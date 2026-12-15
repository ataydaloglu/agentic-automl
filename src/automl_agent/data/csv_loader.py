"""Load a user's CSV file as features X and an encoded target y (for the demo)."""
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_csv(path: Path, target: str, task: str) -> tuple[pd.DataFrame, pd.Series, list[str] | None]:
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not in the file. Columns: {list(df.columns)}")
    df = df.dropna(subset=[target])
    X, y = df.drop(columns=[target]), df[target]
    if task == "classification":
        enc = LabelEncoder()
        y = pd.Series(enc.fit_transform(y.astype(str)), name=target, index=X.index)
        return X, y, [str(c) for c in enc.classes_]
    return X, pd.to_numeric(y, errors="raise").astype(float), None
