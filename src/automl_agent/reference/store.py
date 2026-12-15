"""Save and load the reference JSON file (results/reference/dataset_benchmark.json).

File layout:
{
  "created_at": ..., "setup": {cv_folds, seed, cv_shuffle, preprocessing, metrics, versions},
  "datasets": {name: {task, openml_id, rows, features, max_rows, primary_metric,
                      best_model, worst_model, spread,
                      models: {model: {params, fit_time_s,
                                       val: {metric: {mean, std}}, train: {metric: {mean, std}}}}}}
}
"""
import json
from pathlib import Path

from automl_agent.config import RESULTS
from automl_agent.reference.lookup import Reference
from automl_agent.utils.json_safe import to_json_safe

REFERENCE_PATH = RESULTS / "reference" / "dataset_benchmark.json"


def save_reference(data: dict, path: Path = REFERENCE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_json_safe(data), indent=2), encoding="utf-8")
    return path


def load_reference(path: Path = REFERENCE_PATH) -> Reference:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/benchmark_datasets.py once to create it.")
    return Reference(json.loads(path.read_text(encoding="utf-8")))
