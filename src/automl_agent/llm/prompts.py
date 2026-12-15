"""System prompt and message templates for the agent.

Written for a small model (tested with Qwen2.5-0.5B-Instruct): short sentences,
one tool call per reply, and a compact results table repeated every turn so the
conversation itself can stay short. Nothing here names the dataset.
"""
import json
from typing import Any

from automl_agent.models.simplify import simplify_hint

# The system prompt is built from parts so that every variant used in the experiments can be
# reproduced exactly (results/prompts/<hash>.txt holds each text):
#   28e66511f0  no defaults-first line, no reason, fixed 0.05 gap rule      (first qwen3 / 0.5B runs)
#   4647ed88d8  + defaults-first line                                       (defaults-first)
#   c1e930028f  + reason line, overfit hints instead of the fixed rule      (reason + hints)
#   ee6ac58416  + reason line, neutral gap sentence (current default)       (no hints)
P_GOAL = ("You are an AutoML agent. Goal: the highest validation score (higher is better) "
          "within {budget} training runs.\n"
          "Reply with exactly ONE tool call, never plain text. Tools: train_model, finish.\n")
P_REASON = 'Every call has a "reason": one short sentence on why you chose it (based on the results).\n'
P_STEPS = ("Never repeat a config that is already in the results table.\n"
           "Each step, decide: try a NEW model, or TUNE the best model (change one or two params).\n")
P_DEFAULTS_FIRST = ("The first run of every model always uses its default settings (params are ignored). "
                    "So to try a new model, call train_model with the model name and empty params.\n")
P_STRATEGY = ("First try several different models. Then tune the best one. "
              "If tuning stops helping, try the next best model.\n")
GAP_TEXT = {
    "fixed_rule": "If train score is much higher than val score (gap above 0.05), make the model simpler.\n",
    "hints": ("gap = train score - val score. Tree models often have train 1.0, so a big gap alone is normal.\n"
              'Watch the "Overfit check" line: if the gap grew and val fell, make that model simpler '
              '(see "simplify").\n'),
    "neutral": "gap = train score - val score. A large gap between train and validation scores can indicate overfitting.\n",
}
P_END = "When no runs are left, call finish."


def system_prompt(budget: int, overfit_hints: bool = False, reason_field: bool = True,
                  defaults_first: bool = True, gap_text: str | None = None) -> str:
    """gap_text: fixed_rule | hints | neutral (default: hints if overfit_hints else neutral)."""
    gap = gap_text or ("hints" if overfit_hints else "neutral")
    return (P_GOAL.format(budget=budget) + (P_REASON if reason_field else "") + P_STEPS
            + (P_DEFAULTS_FIRST if defaults_first else "") + P_STRATEGY + GAP_TEXT[gap] + P_END)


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
                  overfit_hints: bool = False, reason_field: bool = True) -> str:
    reason = ', "reason": "<one sentence>"' if reason_field else ""
    return (f"Task: {profile['profile']['task']}. Metric: {profile['metric']} (higher is better). "
            f"Budget: {budget} training runs.\n"
            f"Data: {profile_text(profile['profile'])}\n"
            f"Models and allowed param values:\n{catalog_text(catalog, overfit_hints)}\n"
            'Tool call format: {"name": "train_model", "arguments": {"model": "<model>", "params": {<param>: <value>}'
            + reason + "}}")


def results_table(rows: list[dict[str, Any]], show_scores: bool = True) -> str:
    """rows: run_id, model, changed (non-default params), val, gap, or error.

    show_scores=False (no-feedback experiment): only the configs already chosen are listed."""
    if not show_scores:
        if not rows:
            return "Configs chosen so far: none."
        return "\n".join(["Configs chosen so far (scores are not shown):"] + [
            f"{r['run_id']}. {r['model']} {json.dumps(r['changed'], separators=(',', ':'))}"
            + (" -> error" if r.get("error") else "") for r in rows])
    if not rows:
        return "Results so far: none."
    lines = ["Results so far (val score, higher is better):"]
    for r in rows:
        cfg = f"{r['model']} {json.dumps(r['changed'], separators=(',', ':'))}"
        lines.append(f"{r['run_id']}. {cfg} -> " + (f"error" if r.get("error") else
                                                     f"val {r['val']:.4f}, gap {r['gap']:.3f}"))
    return "\n".join(lines)


def state_note(rows: list[dict[str, Any]], runs_remaining: int, untried_models: list[str],
               best: dict[str, Any] | None, overfit: str | None = None, defaults_first: bool = True,
               feedback: bool = True) -> str:
    parts = [results_table(rows, show_scores=feedback)]
    if best and feedback:
        parts.append(f"Best: run {best['run_id']} {best['model']} val {best['val']:.4f}.")
    if overfit and feedback:
        parts.append(overfit)
    parts.append(f"Runs left: {runs_remaining}.")
    if runs_remaining == 0:
        parts.append('No runs left. Call finish: {"name": "finish", "arguments": {"reason": "..."}}')
    else:
        if untried_models:
            first = " (first run uses default settings)" if defaults_first else ""
            parts.append(f"Models not tried yet{first}: {', '.join(untried_models)}.")
        parts.append("Next: call train_model (a new model, or the best model with changed params) or finish."
                     if feedback else "Next: call train_model with a config that is not in the list yet.")
    return "\n".join(parts)


# No-feedback experiment: the agent never sees scores, it only chooses configs.
P_ZERO_SHOT = ("You will NOT see any scores: you only choose configs, they are trained without showing you "
               "the results. Choose {budget} different configs that together are most likely to include the "
               "best model for this data (use the data summary). The config with the best validation score "
               "is picked automatically at the end.\n")
P_REASON_ZERO_SHOT = 'Every call has a "reason": one short sentence on why you chose it (based on the data).\n'


def one_shot_system_prompt(reason_field: bool = True, defaults_first: bool = True) -> str:
    """Fair zero-shot: one training run, told plainly that its single choice is the final model."""
    return ("You are an AutoML agent. You have exactly ONE training run: the model you choose now is the final "
            "model, there is no second try. Goal: the highest validation score (higher is better).\n"
            "Reply with exactly ONE tool call, never plain text. Tool: train_model.\n"
            + ('Every call has a "reason": one short sentence on why you chose it.\n' if reason_field else "")
            + (P_DEFAULTS_FIRST.replace("The first run of every model", "Your run")
               .replace("So to try a new model, call", "So call") if defaults_first else "")
            + "Choose the model you expect to score best on this data, based on the data summary. "
              "Do not start with a weak baseline: this is your only try.\n")


def zero_shot_system_prompt(budget: int, reason_field: bool = True, defaults_first: bool = True) -> str:
    return (P_GOAL.format(budget=budget).replace("Tools: train_model, finish.", "Tool: train_model.")
            + (P_REASON_ZERO_SHOT if reason_field else "")
            + "Never choose a config that is already in the list.\n"
            + (P_DEFAULTS_FIRST if defaults_first else "") + P_ZERO_SHOT.format(budget=budget))


NO_TOOL_CALL = ("Your reply was not a valid tool call. Reply with exactly one tool call in this format: "
                '<tool_call>{"name": "train_model", "arguments": {"model": "...", "params": {...}}}</tool_call>')


def parse_error_message(errors: list[str]) -> str:
    return "Your tool call could not be read: " + " ".join(errors) + " " + NO_TOOL_CALL


DEFAULTS_FIRST = ("Rule: the first run of {model} always uses its default settings, so your params were "
                  "not used. Tune it from the next run on if it looks promising.")
DEFAULTS_FIRST_BLIND = ("Rule: the first run of {model} always uses its default settings, so your params were "
                        "not used. You can choose other params for it in a later config.")
REPEATED_CONFIG = "That config is already in the results table (no run used). Choose a different config."
FAILED_CALL = "Your last call failed: {error} Fix it and call again."
