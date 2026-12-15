"""Uniform tool responses: {"status": "ok", ...} or {"status": "error", "error": ..., "budget_used": false}."""
from typing import Any


def ok(**payload: Any) -> dict[str, Any]:
    return {"status": "ok", **payload}


def error(message: str, **payload: Any) -> dict[str, Any]:
    return {"status": "error", "error": message, "budget_used": False, **payload}
