"""System prompt and message templates for the agent.

Written for a small model (tested with Qwen2.5-0.5B-Instruct): short sentences,
one tool call per reply, and a compact results table repeated every turn so the
conversation itself can stay short. Nothing here names the dataset.
"""
import json
from typing import Any

from automl_agent.models.simplify import simplify_hint

SYSTEM_PROMPT = """You are an AutoML agent. Goal: the highest validation score (higher is better) \
within {budget} training runs.
Reply with exactly ONE tool call, never plain text. Tools: train_model, finish.
Every call has a "reason": one short sentence on why you chose it (based on the results).
Never repeat a config that is already in the results table.
Each step, decide: try a NEW model, or TUNE the best model (change one or two params).
The first run of every model always uses its default settings (params are ignored). \
So to try a new model, call train_model with the model name and empty params.
First try several different models. Then tune the best one. If tuning stops helping, try the next best model.
gap = train score - val score. A large gap between train and validation scores can indicate overfitting.
{hints}When no runs are left, call finish."""

# Only with LoopConfig.overfit_hints (ablation; default off: the agent reads the raw numbers itself)
HINTS_RULES = """Tree models often have train 1.0, so a big gap alone is normal.
Watch the "Overfit check" line: if the gap grew and val fell, make that model simpler (see "simplify").
"""


def system_prompt(budget: int, overfit_hints: bool = False) -> str:
    return SYSTEM_PROMPT.format(budget=budget, hints=HINTS_RULES if overfit_hints else "")


def catalog_text(catalog: dict[str, Any], overfit_hints: bool = False) -> str:
    """One line per model: name: param [values] (default d); ... (+ simplify hint in the ablation)"""
    lines = []
    for name, m in catalog["models"].items():
        params = "; ".join(f"{p} {json.dumps(s['values'])} (default {json.dumps(s['default'])})"
                           for p, s in m["params"].items())
        lines.append(f"- {name}: {params}" + (f". simplify: {simplify_hint(name)}" if overfit_hints else ""))
    return "\n".join(lines)


def profile_text(p: dict[str, Any]) -> str:
    t = p["target"]
    target = (f"{t['n_classes']} classes, imbalance ratio {t['imbalance_ratio']}" if "n_classes" in t
              else f"continuous, skew {t['skew']}")
    f = p["features"]
    corr = next(iter(p.get("correlations", {}).values()), {})
    return (f"{p['n_rows_train']} rows, {p['n_features']} features ({f['numeric']} numeric, "
            f"{f['categorical']} categorical), missing {p['missing_value_fraction']}, target {target}, "
            f"{f.get('highly_skewed_features', 0)} skewed features, "
            f"max abs correlation with target {corr.get('max', 'n/a')}.")


def intro_message(profile: dict[str, Any], catalog: dict[str, Any], budget: int,
                  overfit_hints: bool = False) -> str:
    return (f"Task: {profile['profile']['task']}. Metric: {profile['metric']} (higher is better). "
            f"Budget: {budget} training runs.\n"
            f"Data: {profile_text(profile['profile'])}\n"
            f"Models and allowed param values:\n{catalog_text(catalog, overfit_hints)}\n"
            'Tool call format: {"name": "train_model", "arguments": {"model": "<model>", "params": {<param>: <value>}, '
            '"reason": "<one sentence>"}}')


def results_table(rows: list[dict[str, Any]]) -> str:
    """rows: run_id, model, changed (non-default params), val, gap, or error."""
    if not rows:
        return "Results so far: none."
    lines = ["Results so far (val score, higher is better):"]
    for r in rows:
        cfg = f"{r['model']} {json.dumps(r['changed'], separators=(',', ':'))}"
        lines.append(f"{r['run_id']}. {cfg} -> " + (f"error" if r.get("error") else
                                                     f"val {r['val']:.4f}, gap {r['gap']:.3f}"))
    return "\n".join(lines)


def state_note(rows: list[dict[str, Any]], runs_remaining: int, untried_models: list[str],
               best: dict[str, Any] | None, overfit: str | None = None) -> str:
    parts = [results_table(rows)]
    if best:
        parts.append(f"Best: run {best['run_id']} {best['model']} val {best['val']:.4f}.")
    if overfit:
        parts.append(overfit)
    parts.append(f"Runs left: {runs_remaining}.")
    if runs_remaining == 0:
        parts.append('No runs left. Call finish: {"name": "finish", "arguments": {"reason": "..."}}')
    else:
        if untried_models:
            parts.append(f"Models not tried yet (first run uses default settings): {', '.join(untried_models)}.")
        parts.append("Next: call train_model (a new model, or the best model with changed params) or finish.")
    return "\n".join(parts)


NO_TOOL_CALL = ("Your reply was not a valid tool call. Reply with exactly one tool call in this format: "
                '<tool_call>{"name": "train_model", "arguments": {"model": "...", "params": {...}}}</tool_call>')


def parse_error_message(errors: list[str]) -> str:
    return "Your tool call could not be read: " + " ".join(errors) + " " + NO_TOOL_CALL


DEFAULTS_FIRST = ("Rule: the first run of {model} always uses its default settings, so your params were "
                  "not used. Tune it from the next run on if it looks promising.")
REPEATED_CONFIG = "That config is already in the results table (no run used). Choose a different config."
FAILED_CALL = "Your last call failed: {error} Fix it and call again."
