"""Cache run results keyed by (dataset, seed, folds, model, params) so repeats are not retrained.

In memory by default; pass a directory to also keep results on disk between
sessions (one JSON file per key). The dataset key is harness-side only.
"""
import hashlib
import json
from pathlib import Path
from typing import Any


def cache_key(dataset: str, seed: int, cv_folds: int, model: str, params: dict[str, Any]) -> str:
    payload = json.dumps([dataset, seed, cv_folds, model, params], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


class RunCache:
    def __init__(self, directory: Path | None = None):
        self.directory = directory
        self.memory: dict[str, dict[str, Any]] = {}
        if directory:
            directory.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> dict[str, Any] | None:
        if key in self.memory:
            return self.memory[key]
        if self.directory and (path := self.directory / f"{key}.json").exists():
            self.memory[key] = json.loads(path.read_text(encoding="utf-8"))
            return self.memory[key]
        return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        self.memory[key] = value
        if self.directory:
            (self.directory / f"{key}.json").write_text(json.dumps(value), encoding="utf-8")
