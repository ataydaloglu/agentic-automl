"""Tool: return the anonymous profile of the training split (no names, no test data)."""
from typing import Any

from automl_agent.data.profiler import profile
from automl_agent.tools.context import ToolContext
from automl_agent.tools.responses import ok


def profile_dataset(ctx: ToolContext) -> dict[str, Any]:
    d = ctx.data
    return ok(metric=ctx.metric, profile=profile(d.X_train, d.y_train, d.task))
