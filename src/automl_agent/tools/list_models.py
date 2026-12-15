"""Tool: return the allowed models and parameter values for the task.

Output is compact JSON-able data so a small LLM can copy names and values exactly.
"""
from typing import Any

from automl_agent.models.catalog import CATALOG
from automl_agent.models.search_space import space


def list_models(task: str) -> dict[str, Any]:
    if task not in CATALOG:
        return {"error": f"Unknown task '{task}'. Allowed: {list(CATALOG)}."}
    return {
        "task": task,
        "models": {
            name: {
                "description": spec.description,
                "params": {p.name: {"values": list(p.values), "default": p.default, "description": p.description}
                           for p in space(task, name).values()},
            }
            for name, spec in CATALOG[task].items()
        },
        "note": "Omitted params use their default. Use only the listed models, params and values.",
    }
