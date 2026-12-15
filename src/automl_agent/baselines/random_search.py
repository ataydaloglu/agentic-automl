"""Random search baseline: draw model and param values uniformly from the same catalog, same budget.

Uses the same tools as the agent (train_model, finish), so caching, budget rules,
CV and the final test scoring are identical. A draw that repeats an earlier config
is a cache hit and costs no budget, like for the agent. No LLM, no defaults-first rule.
"""
import random
import time
from typing import Any

from automl_agent.agent.logger import RunLogger
from automl_agent.tools.context import ToolContext
from automl_agent.tools.list_models import catalog_for_task
from automl_agent.tools.registry import call_tool


def draw_config(catalog: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any]]:
    model = rng.choice(sorted(catalog["models"]))
    params = {p: rng.choice(spec["values"]) for p, spec in sorted(catalog["models"][model]["params"].items())}
    return model, params


def run_random_search(ctx: ToolContext, search_seed: int, logger: RunLogger | None = None,
                      max_draws: int | None = None) -> dict[str, Any]:
    """Returns a dict shaped like the agent's result (final, steps, repeats, ...)."""
    rng = random.Random(search_seed)
    catalog = catalog_for_task(ctx.task)
    max_draws = max_draws or 50 * ctx.budget.max_runs
    t0 = time.perf_counter()
    draws = repeats = errors = 0
    while not ctx.budget.exhausted and draws < max_draws:
        draws += 1
        model, params = draw_config(catalog, rng)
        result = call_tool(ctx, "train_model", {"model": model, "params": params})
        repeats += bool(result.get("cached"))
        errors += result.get("status") == "error"
        if logger:
            logger.step(step=draws, tool_call={"name": "train_model", "arguments": {"model": model, "params": params}},
                        result=result, reason=None, state_note=None, llm_raw=None, parse_errors=[])
    final = None
    if ctx.history.best() is not None:
        call_tool(ctx, "finish")
        final = ctx.final
    return {"final": final, "finished_by": "auto",
            "stop_reason": "budget_exhausted" if ctx.budget.exhausted else "max_draws",
            "steps": draws, "llm_failures": errors, "repeats": repeats,
            "tool_calls": {"train_model": draws, "finish": int(final is not None)},
            "models_tried": list(dict.fromkeys(r.model for r in ctx.history.successful())),
            "best_curve": ctx.history.best_so_far_curve(), "seconds": round(time.perf_counter() - t0, 1)}
