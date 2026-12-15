"""Pick the final run when the agent did not call finish itself (budget out or step limit)."""
from typing import Any

from automl_agent.tools.context import ToolContext
from automl_agent.tools.registry import call_tool


def auto_finish(ctx: ToolContext) -> dict[str, Any] | None:
    """Finish with the best run by validation score (ties: lower std). None if nothing trained."""
    if ctx.finished:
        return ctx.final
    if ctx.history.best() is None:
        return None
    call_tool(ctx, "finish")
    return ctx.final
