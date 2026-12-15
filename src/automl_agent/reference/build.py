"""Turn benchmark runs into the reference dict and the flat CSV tables."""
from datetime import datetime, timezone

import pandas as pd

from automl_agent.data.loader import Dataset
from automl_agent.evaluation.cross_validation import CVResult
from automl_agent.evaluation.metrics import SCORERS, primary_metric
from automl_agent.utils.versions import library_versions


def model_entry(params: dict, res: CVResult) -> dict:
    return {
        "params": params,
        "fit_time_s": round(res.fit_time, 3),
        "val": {m: {"mean": res.val_mean[m], "std": res.val_std[m]} for m in res.val_mean},
        "train": {m: {"mean": res.train_mean[m], "std": res.train_std[m]} for m in res.train_mean},
    }


def dataset_entry(ds: Dataset, models: dict[str, dict]) -> dict:
    metric = primary_metric(ds.spec.task)
    scores = {m: e["val"][metric]["mean"] for m, e in models.items()}
    best, worst = max(scores, key=scores.get), min(scores, key=scores.get)
    return {
        "task": ds.spec.task, "openml_id": ds.spec.openml_id, "max_rows": ds.spec.max_rows,
        "rows": len(ds.X), "features": ds.X.shape[1], "n_classes": len(ds.class_names) if ds.class_names else None,
        "primary_metric": metric, "best_model": best, "worst_model": worst,
        "spread": scores[best] - scores[worst], "models": models,
    }


def setup_info(cv_folds: int, seed: int) -> dict:
    return {
        "cv_folds": cv_folds, "cv_shuffle": True, "seed": seed,
        "cv_splitter": "StratifiedKFold (classification), KFold (regression)",
        "subsample": "train_test_split with random_state=seed, stratified for classification",
        "preprocessing": "numeric: median impute + StandardScaler; categorical: mode impute + OneHotEncoder; "
                         "target not scaled",
        "metrics": SCORERS, "primary_metric": {"classification": "f1_macro", "regression": "r2"},
        "versions": library_versions(),
    }


def build_reference(entries: dict[str, dict], cv_folds: int, seed: int) -> dict:
    return {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "setup": setup_info(cv_folds, seed), "datasets": entries}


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
            rows.append(row)
        metric = d["primary_metric"]
        score = lambda m: d["models"][m]["val"][metric]["mean"]  # noqa: E731
        summary.append({"dataset": name, "task": d["task"], "metric": metric, "rows": d["rows"],
                        "features": d["features"], "best_model": d["best_model"],
                        "best": round(score(d["best_model"]), 4), "worst_model": d["worst_model"],
                        "worst": round(score(d["worst_model"]), 4), "spread": round(d["spread"], 4)})
    return pd.DataFrame(rows), pd.DataFrame(summary)
