"""Tool: return the runs so far (compact), the best run and the best score per model."""
from typing import Any

from automl_agent.tools.context import ToolContext
from automl_agent.tools.responses import ok


def get_history(ctx: ToolContext, last: Any = 10) -> dict[str, Any]:
    try:
        last = max(1, min(int(last), 50))
    except (TypeError, ValueError):
        last = 10
    return ok(metric=ctx.metric, runs_remaining=ctx.budget.remaining, **ctx.history.summary(last))
