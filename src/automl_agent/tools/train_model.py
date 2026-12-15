"""Tool: validate a config, train it with CV on the training split, return scores or a readable error.

Budget: one run per successful, non-cached training. Invalid requests, training
errors and cache hits cost nothing.
"""
import time
from typing import Any

from automl_agent.evaluation.cross_validation import run_cv
from automl_agent.models.factory import build_estimator
from automl_agent.preprocessing.pipeline import with_preprocessing
from automl_agent.runs import RunRecord, cache_key
from automl_agent.tools.context import ToolContext
from automl_agent.tools.responses import error, ok
from automl_agent.tools.validation import validate_config


def _train(ctx: ToolContext, model: str, params: dict[str, Any]) -> dict[str, Any]:
    d = ctx.data
    pipe = with_preprocessing(d.X_train, build_estimator(d.task, model, params, d.seed), d.task)
    t0 = time.perf_counter()
    res = run_cv(pipe, d.X_train, d.y_train, d.task, n_splits=ctx.cv_folds, seed=d.seed)
    metric = ctx.metric
    return {"val_score": res.val_mean[metric], "val_std": res.val_std[metric],
            "train_score": res.train_mean[metric],
            "extra": {m: v for m, v in res.val_mean.items() if m != metric},
            "fit_time_s": round(time.perf_counter() - t0, 2)}


def _response(ctx: ToolContext, run: RunRecord) -> dict[str, Any]:
    return ok(
        run_id=run.run_id, model=run.model, params=run.params, metric=ctx.metric,
        val_score=round(run.val_score, 4), val_std=round(run.val_std, 4),
        train_score=round(run.train_score, 4), overfit_gap=round(run.overfit_gap, 4),
        **{f"val_{k}": round(v, 4) for k, v in run.extra.items()},
        fit_time_s=run.fit_time_s, cached=run.cached, budget_used=not run.cached,
        runs_remaining=ctx.budget.remaining,
        best_val_score_so_far=round(ctx.history.best().val_score, 4),
    )


def train_model(ctx: ToolContext, model: Any = None, params: Any = None) -> dict[str, Any]:
    if ctx.finished:
        return error("The session is finished. No more training.")
    check = validate_config(ctx.task, model, params)
    if not check.ok:
        return error(check.error_message(), runs_remaining=ctx.budget.remaining)

    key = cache_key(ctx.data.dataset_name, ctx.data.seed, ctx.cv_folds, check.model, check.params)
    cached = ctx.cache.get(key)
    if cached is None and ctx.budget.exhausted:
        return error("No runs left in the budget. Call finish with the best run_id.", runs_remaining=0)

    if cached is None:
        try:
            cached = _train(ctx, check.model, check.params)
        except Exception as e:  # training failure: report, do not charge budget
            msg = f"Training failed: {type(e).__name__}: {str(e)[:200]}. Try other params or another model."
            ctx.history.add(RunRecord(ctx.history.next_id(), check.model, check.params, error=msg))
            return error(msg, runs_remaining=ctx.budget.remaining)
        ctx.cache.put(key, cached)
        ctx.budget.spend()
        is_cached = False
    else:
        is_cached = True

    run = ctx.history.add(RunRecord(ctx.history.next_id(), check.model, check.params, cached=is_cached, **cached))
    return _response(ctx, run)
