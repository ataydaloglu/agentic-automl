"""CLI: run every catalog model with default params on every dataset and store the result as a reference.

Uses exactly the agent's setup: the same anonymous train/test split, the same
preprocessing, 5-fold CV on the training split, plus one test-set score per model.

Writes:
  results/reference/dataset_benchmark.json      full setup + every score (load with automl_agent.reference)
  results/tables/dataset_benchmark.csv          one row per dataset x model
  results/tables/dataset_benchmark_summary.csv  best / worst model per dataset

Run it once; later comparisons read the stored files instead of rerunning.
Usage: python scripts/benchmark_datasets.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from automl_agent.config import RESULTS_TABLES  # noqa: E402
from automl_agent.data import list_datasets, prepare_task_data  # noqa: E402
from automl_agent.evaluation.cross_validation import run_cv  # noqa: E402
from automl_agent.evaluation.final_test import score_on_test  # noqa: E402
from automl_agent.evaluation.metrics import primary_metric  # noqa: E402
from automl_agent.models.catalog import default_model, model_names  # noqa: E402
from automl_agent.preprocessing.pipeline import with_preprocessing  # noqa: E402
from automl_agent.reference import save_reference  # noqa: E402
from automl_agent.reference.build import build_reference, dataset_entry, model_entry, to_tables  # noqa: E402

SEED = 0
CV_FOLDS = 5
TEST_SIZE = 0.2


def benchmark(name: str) -> dict:
    data = prepare_task_data(name, seed=SEED, test_size=TEST_SIZE)
    task, metric = data.task, primary_metric(data.task)
    models = {}
    for model in model_names(task):
        estimator = default_model(task, model, SEED)
        pipe = with_preprocessing(data.X_train, estimator, task)
        res = run_cv(pipe, data.X_train, data.y_train, task, n_splits=CV_FOLDS, seed=SEED)
        test = score_on_test(with_preprocessing(data.X_train, default_model(task, model, SEED), task), data)
        models[model] = model_entry(estimator.get_params(), res, test)
        print(f"{name:22s} {model:24s} {metric}={res.val_mean[metric]:.4f} ± {res.val_std[metric]:.4f}"
              f"  test={test[metric]:.4f}")
    return dataset_entry(data, models)


def main() -> None:
    reference = build_reference({n: benchmark(n) for n in list_datasets()}, CV_FOLDS, SEED, TEST_SIZE)
    path = save_reference(reference)
    per_model, summary = to_tables(reference)
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    per_model.to_csv(RESULTS_TABLES / "dataset_benchmark.csv", index=False)
    summary.to_csv(RESULTS_TABLES / "dataset_benchmark_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Reference saved to {path}")


if __name__ == "__main__":
    main()
