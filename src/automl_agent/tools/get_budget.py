"""Tool: return how many training runs are used and left."""
from typing import Any

from automl_agent.tools.context import ToolContext
from automl_agent.tools.responses import ok


def get_budget(ctx: ToolContext) -> dict[str, Any]:
    return ok(**ctx.budget.to_dict(), finished=ctx.finished)
