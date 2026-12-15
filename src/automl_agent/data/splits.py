"""Make the held-out test split and the CV folds once per seed, so agent and baselines share them."""
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


def holdout_split(X: pd.DataFrame, y: pd.Series, task: str, test_size: float = 0.2, seed: int = 0):
    """Returns X_train, X_test, y_train, y_test (stratified for classification)."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y if task == "classification" else None
    )
    return (X_tr.reset_index(drop=True), X_te.reset_index(drop=True),
            y_tr.reset_index(drop=True), y_te.reset_index(drop=True))


def cv_splitter(task: str, n_splits: int = 5, seed: int = 0):
    cls = StratifiedKFold if task == "classification" else KFold
    return cls(n_splits=n_splits, shuffle=True, random_state=seed)
