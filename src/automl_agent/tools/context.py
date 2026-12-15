"""Shared state for one agent session on one dataset: data, budget, history, cache.

The agent never sees this object, only what the tools return.
"""
from dataclasses import dataclass, field
from typing import Any

from automl_agent.data.task_data import TaskData
from automl_agent.evaluation.metrics import primary_metric
from automl_agent.runs import Budget, History, RunCache


@dataclass
class ToolContext:
    data: TaskData
    budget: Budget
    cv_folds: int = 5
    cache: RunCache = field(default_factory=RunCache)
    history: History = field(default_factory=History)
    final: dict[str, Any] | None = None   # set by finish (harness reads it for scoring)
    final_pipeline: Any = field(default=None, repr=False)  # fitted on the train split by finish (harness only)

    @property
    def task(self) -> str:
        return self.data.task

    @property
    def metric(self) -> str:
        return primary_metric(self.task)

    @property
    def finished(self) -> bool:
        return self.final is not None


def make_context(data: TaskData, max_runs: int = 20, cv_folds: int = 5, cache: RunCache | None = None) -> ToolContext:
    return ToolContext(data=data, budget=Budget(max_runs), cv_folds=cv_folds, cache=cache or RunCache())
