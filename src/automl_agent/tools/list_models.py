"""Tool: return the allowed models and parameter values for the current task.

Output is compact so a small LLM can copy names and values exactly.
"""
from typing import Any

from automl_agent.models.catalog import CATALOG
from automl_agent.models.search_space import space


def catalog_for_task(task: str) -> dict[str, Any]:
    if task not in CATALOG:
        return {"status": "error", "error": f"Unknown task '{task}'. Allowed: {list(CATALOG)}.", "budget_used": False}
    return {
        "status": "ok",
        "task": task,
        "models": {
            name: {
                "description": spec.description,
                "params": {p.name: {"values": list(p.values), "default": p.default}
                           for p in space(task, name).values()},
            }
            for name, spec in CATALOG[task].items()
        },
        "note": "Omitted params use their default. Use only the listed models, params and values.",
    }


def list_models(ctx) -> dict[str, Any]:
    return catalog_for_task(ctx.task)
