"""JSON schemas for every tool, in the OpenAI/Qwen/Ollama function-calling format.

The model enum is filled per task, so the LLM only sees models it may use.
"""
from typing import Any

from automl_agent.models.catalog import model_names


def _fn(name: str, description: str, properties: dict[str, Any] | None = None,
        required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or [],
                       "additionalProperties": False}}}


def tool_schemas(task: str) -> list[dict[str, Any]]:
    return [
        _fn("profile_dataset", "Describe the training data: size, task, target, feature statistics."),
        _fn("list_models", "List the allowed models with their allowed parameter values and defaults."),
        _fn("train_model",
            "Train one model with 5-fold cross-validation on the training data. Uses one run of the budget. "
            "Returns validation score, training score and overfit gap (higher scores are better).",
            {"model": {"type": "string", "enum": model_names(task)},
             "params": {"type": "object", "description": "Parameter values chosen from list_models. "
                                                         "Leave out a parameter to use its default."}},
            ["model"]),
        _fn("get_history", "Show past runs, the best run and the best validation score per model.",
            {"last": {"type": "integer", "description": "How many recent runs to show (default 10)."}}),
        _fn("get_budget", "Show how many training runs are used and remaining."),
        _fn("finish", "Finish and submit a run as the final choice. Call once, when done or out of budget.",
            {"run_id": {"type": "integer", "description": "The run to submit. Default: the best run."}}),
    ]
