"""CLI: run default models on every dataset with 5-fold CV and store the result as a reference.

Writes:
  results/reference/dataset_benchmark.json   full setup + every score (load with automl_agent.reference)
  results/tables/dataset_benchmark.csv        one row per dataset x model (mean and std per metric)
  results/tables/dataset_benchmark_summary.csv  best / worst model per dataset

Run it once; later comparisons read the stored files instead of rerunning.
Usage: python scripts/benchmark_datasets.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from automl_agent.config import RESULTS_TABLES  # noqa: E402
from automl_agent.data import list_datasets, load_dataset  # noqa: E402
from automl_agent.evaluation.cross_validation import run_cv  # noqa: E402
from automl_agent.evaluation.metrics import primary_metric  # noqa: E402
from automl_agent.models.catalog import default_model, model_names  # noqa: E402
from automl_agent.preprocessing.pipeline import with_preprocessing  # noqa: E402
from automl_agent.reference import save_reference  # noqa: E402
from automl_agent.reference.build import build_reference, dataset_entry, model_entry, to_tables  # noqa: E402

SEED = 0
CV_FOLDS = 5


def benchmark(name: str) -> dict:
    ds = load_dataset(name, seed=SEED)
    task, metric = ds.spec.task, primary_metric(ds.spec.task)
    models = {}
    for model in model_names(task):
        estimator = default_model(task, model, SEED)
        res = run_cv(with_preprocessing(ds.X, estimator), ds.X, ds.y, task, n_splits=CV_FOLDS, seed=SEED)
        models[model] = model_entry(estimator.get_params(), res)
        print(f"{name:22s} {model:20s} {metric}={res.val_mean[metric]:.4f} ± {res.val_std[metric]:.4f}")
    return dataset_entry(ds, models)


def main() -> None:
    reference = build_reference({n: benchmark(n) for n in list_datasets()}, CV_FOLDS, SEED)
    path = save_reference(reference)
    per_model, summary = to_tables(reference)
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    per_model.to_csv(RESULTS_TABLES / "dataset_benchmark.csv", index=False)
    summary.to_csv(RESULTS_TABLES / "dataset_benchmark_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Reference saved to {path}")


if __name__ == "__main__":
    main()
