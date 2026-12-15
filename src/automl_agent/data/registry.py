"""Registry of the benchmark datasets: name, source, target column, task type, difficulty.

All datasets are small, numeric and chosen so that model choice matters.
"""
from dataclasses import dataclass
from typing import Literal

TaskType = Literal["classification", "regression"]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    task: TaskType
    openml_id: int
    max_rows: int | None = None  # stratified/random subsample size, None = all rows
    note: str = ""


DATASETS: dict[str, DatasetSpec] = {
    spec.name: spec
    for spec in [
        # classification
        DatasetSpec("phoneme", "classification", 1489, note="non-linear, 2 classes"),
        DatasetSpec("magic_telescope", "classification", 1120, max_rows=5000, note="linear vs boosting gap"),
        DatasetSpec("steel_plates_fault", "classification", 40982, note="7 classes, imbalanced"),
        DatasetSpec("sonar", "classification", 40, note="208 rows, 60 features"),
        DatasetSpec("wall_robot_navigation", "classification", 1497, note="4 classes, trees far ahead"),
        # regression
        DatasetSpec("airfoil_self_noise", "regression", 44957, note="non-linear"),
        DatasetSpec("concrete_strength", "regression", 44959, note="non-linear"),
        DatasetSpec("california_housing", "regression", 44977, max_rows=2000, note="trees ahead"),
        DatasetSpec("yacht_hydrodynamics", "regression", 42370, note="308 rows, very non-linear"),
        DatasetSpec("kin8nm", "regression", 189, max_rows=3000, note="robot arm, non-linear"),
    ]
}


def get_spec(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Known: {sorted(DATASETS)}")
    return DATASETS[name]


def list_datasets(task: TaskType | None = None) -> list[str]:
    return [n for n, s in DATASETS.items() if task is None or s.task == task]
