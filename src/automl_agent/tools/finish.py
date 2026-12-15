"""Tool: end the session with a final run; it is refit on the whole training split and scored once on the test set.

run_id is optional; by default the best run so far is used. Can only be called once.
"""
from typing import Any

from automl_agent.evaluation.final_test import score_on_test
from automl_agent.models.factory import build_estimator
from automl_agent.preprocessing.pipeline import with_preprocessing
from automl_agent.tools.context import ToolContext
from automl_agent.tools.responses import error, ok


def finish(ctx: ToolContext, run_id: Any = None) -> dict[str, Any]:
    if ctx.finished:
        return error("finish was already called. The session is over.")
    if run_id is None:
        run = ctx.history.best()
        if run is None:
            return error("No successful run yet. Train at least one model before finishing.")
    else:
        try:
            run = ctx.history.get(int(run_id))
        except (TypeError, ValueError):
            run = None
        if run is None or not run.ok:
            ids = [r.run_id for r in ctx.history.successful()]
            return error(f"run_id {run_id!r} is not a successful run. Successful run_ids: {ids}.")

    d = ctx.data
    pipe = with_preprocessing(d.X_train, build_estimator(d.task, run.model, run.params, d.seed), d.task)
    test = score_on_test(pipe, d)
    ctx.final_pipeline = pipe  # harness side: saved by the demo, never returned to the agent
    ctx.final = {"run_id": run.run_id, "model": run.model, "params": run.params,
                 "val_score": run.val_score, "test": test, "runs_used": ctx.budget.used}
    return ok(final_run_id=run.run_id, model=run.model, params=run.params, metric=ctx.metric,
              val_score=round(run.val_score, 4), test_score=round(test[ctx.metric], 4),
              runs_used=ctx.budget.used)
