"""Write a run as a readable episode (episode.md) next to its raw logs.

Harness-side file: it names the dataset; the agent never sees it. One table row per
step: the agent's reason, its call, the feedback (val, train, gap, time) and the best
so far; then the final pick with its validation and test scores.
"""
import json
from pathlib import Path
from typing import Any


def _call_text(call: dict[str, Any] | None) -> str:
    if not call:
        return "(no valid tool call)"
    a = call.get("arguments") or {}
    if call["name"] == "train_model":
        params = json.dumps(a.get("params") or {}, separators=(",", ":"))
        return f"train {a.get('model', '?')} {params}"
    return f"{call['name']} {json.dumps(a, separators=(',', ':'))}" if a else call["name"]


def _feedback_text(result: dict[str, Any] | None) -> tuple[str, str, str, str]:
    """(val, train, gap, note) cells."""
    r = result or {}
    if r.get("status") == "error":
        return "", "", "", "error: " + str(r.get("error", ""))[:90]
    if "val_score" not in r:
        return "", "", "", ""
    if "train_score" not in r:  # finish
        test = r.get("test") or {}
        return f"{r['val_score']:.4f}", "", "", "test " + ", ".join(f"{k} {v:.4f}" for k, v in test.items())
    notes = []
    if r.get("defaults_forced"):
        notes.append("defaults forced")
    if r.get("cached"):
        notes.append("repeat (no run used)")
    else:
        notes.append(f"{r.get('fit_time_s', 0):.1f}s")
    return f"{r['val_score']:.4f}", f"{r['train_score']:.4f}", f"{r['overfit_gap']:.3f}", ", ".join(notes)


def _cell(text: Any) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def _overfit_line(state_note: str | None) -> str:
    for line in (state_note or "").splitlines():
        if line.startswith("Overfit check:"):
            return line[len("Overfit check:"):].strip()
    return ""


def episode_markdown(steps: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    agent = summary.get("agent", {})
    final = agent.get("final") or {}
    lines = [f"# Episode: {summary.get('dataset')} (seed {summary.get('seed')}, budget {summary.get('budget')}, "
             f"LLM {summary.get('llm')})", "",
             f"Finished by: {agent.get('finished_by')} ({agent.get('stop_reason')}), {agent.get('steps')} steps, "
             f"{agent.get('llm_failures')} invalid replies, {agent.get('repeats')} repeats, {agent.get('seconds')} s.",
             "", "| step | agent's reason | call | val | train | gap | best so far | note | overfit check shown next |",
             "|---|---|---|---|---|---|---|---|---|"]
    best = None
    for i, s in enumerate(steps):
        r = s.get("result") or {}
        if r.get("status") == "ok" and "train_score" in r:
            best = r.get("best_val_score_so_far", best)
        val, train, gap, note = _feedback_text(r)
        nxt = _overfit_line(steps[i + 1].get("state_note")) if i + 1 < len(steps) else ""
        lines.append("| " + " | ".join(_cell(x) for x in (
            s.get("step"), s.get("reason") or "", _call_text(s.get("tool_call")), val, train, gap,
            f"{best:.4f}" if best is not None else "", note, nxt)) + " |")
    lines += ["", "## Final"]
    if final:
        lines.append(f"Run {final.get('run_id')}: {final.get('model')} {json.dumps(final.get('params'))}")
        for key, label in (("score", "validation"), ("score_test", "test")):
            sc = summary.get(key)
            if sc:
                lines.append(f"- {label}: agent {sc['agent_score']:.4f} vs reference best {sc['best_model']} "
                             f"{sc['best_score']:.4f} -> {sc['tier']}, {sc['points']:.2f} points")
    else:
        lines.append("No successful run.")
    return "\n".join(lines) + "\n"


def write_episode(run_dir: Path, summary: dict[str, Any]) -> Path:
    steps_file = run_dir / "steps.jsonl"
    steps = [json.loads(line) for line in steps_file.read_text(encoding="utf-8").splitlines()] \
        if steps_file.exists() else []
    path = run_dir / "episode.md"
    path.write_text(episode_markdown(steps, summary), encoding="utf-8")
    return path
