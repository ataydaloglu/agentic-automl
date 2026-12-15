"""Reproducible subsampling of large datasets (stratified for classification)."""
import pandas as pd
from sklearn.model_selection import train_test_split


def subsample(X: pd.DataFrame, y: pd.Series, max_rows: int | None, stratify: bool, seed: int = 0):
    if max_rows is None or len(X) <= max_rows:
        return X, y
    X_s, _, y_s, _ = train_test_split(
        X, y, train_size=max_rows, random_state=seed, stratify=y if stratify else None
    )
    return X_s.reset_index(drop=True), y_s.reset_index(drop=True)
