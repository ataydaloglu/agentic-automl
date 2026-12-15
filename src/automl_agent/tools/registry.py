"""Map tool names to their functions; dispatch a tool call and return a JSON string.

Never raises: unknown tools, bad argument types and unexpected exceptions all
come back as {"status": "error", ...} so the agent can read them and retry.
"""
import json
from typing import Any, Callable

from automl_agent.tools.context import ToolContext
from automl_agent.tools.finish import finish
from automl_agent.tools.get_budget import get_budget
from automl_agent.tools.get_history import get_history
from automl_agent.tools.list_models import list_models
from automl_agent.tools.profile_dataset import profile_dataset
from automl_agent.tools.responses import error
from automl_agent.tools.schemas import tool_schemas
from automl_agent.tools.train_model import train_model

TOOLS: dict[str, tuple[Callable[..., dict[str, Any]], set[str]]] = {
    "profile_dataset": (profile_dataset, set()),
    "list_models": (list_models, set()),
    "train_model": (train_model, {"model", "params"}),
    "get_history": (get_history, {"last"}),
    "get_budget": (get_budget, set()),
    "finish": (finish, {"run_id"}),
}


def call_tool(ctx: ToolContext, name: str, arguments: Any = None) -> dict[str, Any]:
    if name not in TOOLS:
        return error(f"Unknown tool '{name}'. Available tools: {list(TOOLS)}.")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return error(f"Arguments for {name} must be a JSON object.")
    fn, allowed = TOOLS[name]
    unknown = set(arguments) - allowed
    if unknown:
        return error(f"Unknown argument(s) {sorted(unknown)} for {name}. Allowed: {sorted(allowed) or 'none'}.")
    try:
        return fn(ctx, **arguments)
    except Exception as e:  # last line of defence
        return error(f"{name} failed: {type(e).__name__}: {str(e)[:200]}")


def dispatch(ctx: ToolContext, name: str, arguments: Any = None) -> str:
    """Run a tool and return its JSON text for the LLM."""
    return json.dumps(call_tool(ctx, name, arguments), default=str)


def schemas_for(ctx: ToolContext) -> list[dict[str, Any]]:
    return tool_schemas(ctx.task)
