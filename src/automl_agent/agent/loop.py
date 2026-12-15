"""Main loop: ask the LLM, run its tool call, feed back the result, until finish or the budget is used.

Each turn the LLM gets: system prompt, intro (task, data summary, catalog), the
last `window` exchanges, and a state note with a compact results table.

Safety limits for a small model:
- max_steps caps LLM calls in total (default 3 x budget)
- max_consecutive_failures stops the run after repeated invalid replies or failed calls
- max_consecutive_repeats stops the run if it keeps asking for configs it already tried
- only the first tool call of a reply is executed
- every call may carry a one-sentence "reason"; it is logged and removed before the tool runs
- the agent sees raw results only (val, train, gap) and judges overfitting itself; with
  overfit_hints=True (ablation) it also gets an "Overfit check" line (agent/overfit.py) and
  per-model "simplify" hints
- defaults_first: a model's first run always uses its default params (the agent's params are
  dropped and it is told so), so a bad first guess cannot rule out a good model
When the loop ends without finish, the best run is finished automatically.
"""
import copy
import random
import time
from dataclasses import dataclass, field
from typing import Any

from automl_agent.agent.feedback import tool_feedback
from automl_agent.agent.logger import RunLogger
from automl_agent.agent.overfit import overfit_note
from automl_agent.agent.selection import auto_finish
from automl_agent.agent.state import ConversationState
from automl_agent.llm import prompts
from automl_agent.llm.base import LLMBackend
from automl_agent.llm.types import LLMReply, ToolCall, assistant_message, tool_message
from automl_agent.models.catalog import model_names
from automl_agent.models.search_space import default_params
from automl_agent.tools.context import ToolContext
from automl_agent.tools.registry import call_tool, schemas_for
from automl_agent.tools.responses import error
from automl_agent.tools.validation import normalize_model_name


@dataclass
class LoopConfig:
    max_steps: int | None = None          # default: 3 x budget
    max_consecutive_failures: int = 5
    max_consecutive_repeats: int = 6
    window: int = 0                       # past exchanges kept verbatim (0: results table only)
    repeat_temperature: float = 0.9       # after a repeat / failure, sample more freely for one turn
    agent_tools: tuple[str, ...] = ("train_model", "finish")  # profile and catalog are in the intro
    defaults_first: bool = True           # first run of every model uses its default params
    overfit_hints: bool = False           # ablation: interpretive overfit messages + simplify hints
    reason_field: bool = True             # ask for a one-sentence "reason" with every call
    gap_text: str | None = None           # system prompt gap line: fixed_rule | hints | neutral (None: from hints)
    one_shot: bool = False                # fair zero-shot: told it has one run; train_model only, no finish
    feedback: bool = True                 # False = no-feedback experiment: the agent never sees scores,
                                          # only train_model; best by val is picked when the budget is used


def system_prompt_for(cfg: "LoopConfig", budget: int) -> str:
    if cfg.one_shot:
        return prompts.one_shot_system_prompt(cfg.reason_field, cfg.defaults_first)
    if not cfg.feedback:
        return prompts.zero_shot_system_prompt(budget, cfg.reason_field, cfg.defaults_first)
    return prompts.system_prompt(budget, cfg.overfit_hints, cfg.reason_field, cfg.defaults_first, cfg.gap_text)


@dataclass
class AgentResult:
    final: dict[str, Any] | None
    finished_by: str                      # "agent" | "auto" | "failed"
    stop_reason: str
    steps: int
    llm_failures: int
    repeats: int
    tool_calls: dict[str, int] = field(default_factory=dict)
    models_tried: list[str] = field(default_factory=list)
    best_curve: list[float | None] = field(default_factory=list)
    seconds: float = 0.0


def _intro(ctx: ToolContext, overfit_hints: bool = False, reason_field: bool = True) -> str:
    return prompts.intro_message(call_tool(ctx, "profile_dataset"), call_tool(ctx, "list_models"),
                                 ctx.budget.max_runs, overfit_hints, reason_field)


def _rows(ctx: ToolContext) -> list[dict[str, Any]]:
    rows = []
    for r in ctx.history.runs:
        if r.cached:
            continue
        defaults = default_params(ctx.task, r.model)
        changed = {k: v for k, v in r.params.items() if defaults.get(k) != v}
        rows.append({"run_id": r.run_id, "model": r.model, "changed": changed, "error": r.error,
                     "val": r.val_score, "gap": r.overfit_gap})
    return rows


def _note(ctx: ToolContext, model_order: list[str], overfit_hints: bool = False,
          defaults_first: bool = True, feedback: bool = True) -> str:
    done = {r.model for r in ctx.history.successful()}
    best = ctx.history.best()
    best_d = {"run_id": best.run_id, "model": best.model, "val": best.val_score} if best else None
    rows = _rows(ctx)
    return prompts.state_note(rows, ctx.budget.remaining, [m for m in model_order if m not in done], best_d,
                              overfit_note(rows) if overfit_hints else None, defaults_first, feedback)


def run_agent(ctx: ToolContext, llm: LLMBackend, logger: RunLogger | None = None,
              cfg: LoopConfig | None = None) -> AgentResult:
    cfg = cfg or LoopConfig()
    max_steps = cfg.max_steps or 3 * ctx.budget.max_runs
    state = ConversationState(system_prompt_for(cfg, ctx.budget.max_runs),
                              _intro(ctx, cfg.overfit_hints, cfg.reason_field), cfg.window)
    single = not cfg.feedback or cfg.one_shot  # these modes end when the budget is used; best by val is picked
    tools = ("train_model",) if single else cfg.agent_tools
    schemas = [s for s in schemas_for(ctx) if s["function"]["name"] in tools]
    if not cfg.reason_field:
        schemas = _without_reason(schemas)
    # untried models are listed in a seeded random order, so list position does not always favour the same model
    model_order = model_names(ctx.task)
    random.Random(ctx.data.seed).shuffle(model_order)
    counts: dict[str, int] = {}
    failures = consecutive = steps = repeats = total_repeats = 0
    stop_reason = "max_steps"
    t0 = time.perf_counter()

    while steps < max_steps:
        if ctx.finished:
            stop_reason = "agent_finished"
            break
        steps += 1
        note = _note(ctx, model_order, cfg.overfit_hints, cfg.defaults_first, cfg.feedback and not cfg.one_shot)
        temperature = cfg.repeat_temperature if state.pending_feedback else None
        reply: LLMReply = llm.chat(state.build(note), schemas, temperature=temperature)
        state.pending_feedback = None
        state.notice = None

        if not reply.tool_calls:
            failures += 1
            consecutive += 1
            state.pending_feedback = (prompts.parse_error_message(reply.parse_errors) if reply.parse_errors
                                      else prompts.NO_TOOL_CALL)
            _log(logger, steps, reply, None, None, note)
            if consecutive >= cfg.max_consecutive_failures:
                stop_reason = "too_many_invalid_replies"
                break
            continue

        call: ToolCall = reply.tool_calls[0]
        reason = _pop_reason(call)
        forced = cfg.defaults_first and _force_defaults(ctx, call)
        if single and call.name != "train_model":
            result = error("Only train_model is available. The best config is picked automatically.")
        else:
            result = call_tool(ctx, call.name, call.arguments)
        counts[call.name] = counts.get(call.name, 0) + 1
        feedback = tool_feedback(result) if cfg.feedback else _blind_feedback(result)
        if forced:
            result["defaults_forced"] = True
            state.notice = (prompts.DEFAULTS_FIRST if cfg.feedback else prompts.DEFAULTS_FIRST_BLIND).format(
                model=call.arguments["model"])
            feedback = state.notice + " " + feedback
        state.add_exchange([assistant_message(LLMReply(content="", tool_calls=[call])),
                            tool_message(call.name, feedback)])
        _log(logger, steps, reply, call, result, note, reason)

        if result.get("status") == "error":
            failures += 1
            consecutive += 1
            state.pending_feedback = prompts.FAILED_CALL.format(error=result["error"])
        else:
            consecutive = 0
        repeats = repeats + 1 if result.get("cached") else 0
        total_repeats += bool(result.get("cached"))
        if repeats:
            state.pending_feedback = prompts.REPEATED_CONFIG

        if repeats >= cfg.max_consecutive_repeats:
            stop_reason = "stuck_repeating"
            break
        if consecutive >= cfg.max_consecutive_failures:
            stop_reason = "too_many_invalid_replies"
            break
        if ctx.budget.exhausted and single:
            stop_reason = "budget_exhausted"
            break
        if ctx.budget.exhausted and not ctx.finished:
            max_steps = min(max_steps, steps + 1)  # one more turn to call finish, then auto-finish

    if ctx.finished:
        stop_reason = "agent_finished"  # also when finish came on the last allowed step
    final = ctx.final
    finished_by = "agent" if final else "auto"
    if not final:
        final = auto_finish(ctx)
        if final is None:
            finished_by = "failed"
        if stop_reason == "max_steps" and ctx.budget.exhausted:
            stop_reason = "budget_exhausted"

    return AgentResult(
        final=final, finished_by=finished_by, stop_reason=stop_reason, steps=steps, llm_failures=failures,
        repeats=total_repeats, tool_calls=counts,
        models_tried=list(dict.fromkeys(r.model for r in ctx.history.successful())),
        best_curve=ctx.history.best_so_far_curve(), seconds=round(time.perf_counter() - t0, 1),
    )


def _blind_feedback(result: dict[str, Any]) -> str:
    """No-feedback mode: confirm the config (or show the request error), never any score."""
    if result.get("status") == "error":
        return tool_feedback(result)
    keep = ("status", "run_id", "model", "params", "cached", "runs_remaining")
    return tool_feedback({k: result[k] for k in keep if k in result})


def _without_reason(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Schemas as before the reason field existed: no reason property, only model required."""
    out = copy.deepcopy(schemas)
    for s in out:
        params = s["function"]["parameters"]
        params["properties"].pop("reason", None)
        if s["function"]["name"] == "train_model":
            params["required"] = ["model"]
    return out


def _pop_reason(call: ToolCall) -> str | None:
    """Take the agent's one-sentence reason out of the arguments (tools do not accept it)."""
    if not isinstance(call.arguments, dict) or "reason" not in call.arguments:
        return None
    args = dict(call.arguments)
    reason = args.pop("reason")
    call.arguments = args
    return str(reason)[:300] if reason is not None else None


def _force_defaults(ctx: ToolContext, call: ToolCall) -> bool:
    """If this trains a known model that has no successful run yet, drop its params (use defaults).

    Returns True when params the agent asked for were dropped."""
    if call.name != "train_model" or not isinstance(call.arguments, dict):
        return False
    model = normalize_model_name(call.arguments.get("model", ""))
    if model not in model_names(ctx.task) or any(r.model == model for r in ctx.history.successful()):
        return False
    params = call.arguments.get("params")
    defaults = default_params(ctx.task, model)
    changed = isinstance(params, dict) and any(defaults.get(k, object()) != v for k, v in params.items())
    call.arguments = {**call.arguments, "model": model, "params": {}}
    return bool(changed)


def _log(logger, step, reply, call, result, note, reason=None) -> None:
    if logger:
        logger.step(step=step, state_note=note, llm_raw=reply.raw, parse_errors=reply.parse_errors, reason=reason,
                    tool_call={"name": call.name, "arguments": call.arguments} if call else None, result=result)
