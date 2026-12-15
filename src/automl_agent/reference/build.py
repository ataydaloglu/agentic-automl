"""Turn benchmark runs into the reference dict and the flat CSV tables."""
from datetime import datetime, timezone

import pandas as pd

from automl_agent.data.registry import get_spec
from automl_agent.data.task_data import TaskData
from automl_agent.evaluation.cross_validation import CVResult
from automl_agent.evaluation.metrics import SCORERS, primary_metric
from automl_agent.utils.versions import library_versions


def model_entry(params: dict, res: CVResult, test: dict[str, float]) -> dict:
    return {
        "params": params,
        "fit_time_s": round(res.fit_time, 3),
        "val": {m: {"mean": res.val_mean[m], "std": res.val_std[m]} for m in res.val_mean},
        "train": {m: {"mean": res.train_mean[m], "std": res.train_std[m]} for m in res.train_mean},
        "test": test,
    }


def dataset_entry(data: TaskData, models: dict[str, dict]) -> dict:
    spec = get_spec(data.dataset_name)
    metric = primary_metric(data.task)
    scores = {m: e["val"][metric]["mean"] for m, e in models.items()}
    best, worst = max(scores, key=scores.get), min(scores, key=scores.get)
    return {
        "task": data.task, "openml_id": spec.openml_id, "max_rows": spec.max_rows,
        "rows_train": len(data.X_train), "rows_test": len(data.X_test), "features": data.X_train.shape[1],
        "n_classes": int(data.y_train.nunique()) if data.task == "classification" else None,
        "primary_metric": metric, "best_model": best, "worst_model": worst,
        "spread": scores[best] - scores[worst], "models": models,
    }


def setup_info(cv_folds: int, seed: int, test_size: float) -> dict:
    return {
        "cv_folds": cv_folds, "cv_shuffle": True, "seed": seed, "test_size": test_size,
        "split": "held-out test split (stratified for classification); CV runs on the training split only; "
                 "'test' scores = refit on the whole training split, scored once on the test split",
        "cv_splitter": "StratifiedKFold (classification), KFold (regression)",
        "subsample": "train_test_split with random_state=seed, stratified for classification",
        "anonymization": "columns shuffled and renamed f0..fN; regression target standardized with train stats",
        "preprocessing": "numeric: median impute + StandardScaler; categorical: mode impute + OneHotEncoder; "
                         "regression target standardized inside each fit (TransformedTargetRegressor)",
        "metrics": SCORERS, "primary_metric": {"classification": "f1_macro", "regression": "r2"},
        "versions": library_versions(),
    }


def build_reference(entries: dict[str, dict], cv_folds: int, seed: int, test_size: float) -> dict:
    return {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "setup": setup_info(cv_folds, seed, test_size), "datasets": entries}


def to_tables(reference: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flat per-model table and one-row-per-dataset summary."""
    rows, summary = [], []
    for name, d in reference["datasets"].items():
        for model, e in d["models"].items():
            row = {"dataset": name, "task": d["task"], "model": model, "fit_time_s": e["fit_time_s"]}
            for split in ("val", "train"):
                for metric, s in e[split].items():
                    row[f"{split}_{metric}_mean"] = round(s["mean"], 4)
                    row[f"{split}_{metric}_std"] = round(s["std"], 4)
            for metric, v in e["test"].items():
                row[f"test_{metric}"] = round(v, 4)
            rows.append(row)
        metric = d["primary_metric"]
        score = lambda m: d["models"][m]["val"][metric]["mean"]  # noqa: E731
        summary.append({"dataset": name, "task": d["task"], "metric": metric, "rows_train": d["rows_train"],
                        "features": d["features"], "best_model": d["best_model"],
                        "best": round(score(d["best_model"]), 4),
                        "best_test": round(d["models"][d["best_model"]]["test"][metric], 4),
                        "worst_model": d["worst_model"],
                        "worst": round(score(d["worst_model"]), 4), "spread": round(d["spread"], 4)})
    return pd.DataFrame(rows), pd.DataFrame(summary)
