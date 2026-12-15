"""Make the held-out test split and the CV folds once per seed, so agent and baselines share them.

For now: the CV splitter. The held-out test split comes with the agent loop.
"""
from sklearn.model_selection import KFold, StratifiedKFold


def cv_splitter(task: str, n_splits: int = 5, seed: int = 0):
    cls = StratifiedKFold if task == "classification" else KFold
    return cls(n_splits=n_splits, shuffle=True, random_state=seed)
