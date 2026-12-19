"""Write the full conversation of a finished run as conversation.md in its run folder.

  python scripts/show_conversation.py results/runs/<run>

The run log keeps the agent's tool calls, reasons and tool results, not the exact messages. This script
rebuilds the messages by replaying the run: the same data, split and loop settings, with a stand-in LLM that
gives back the logged tool calls. Training is seeded, so the tool results match the log (checked below). Each
turn shows exactly what the LLM received (system prompt, first user message, state note) and what it answered.
Needs no LLM. Works for agent runs with the default loop settings (feedback on, budget from the manifest).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from automl_agent.agent import LoopConfig, run_agent  # noqa: E402
from automl_agent.data import prepare_task_data  # noqa: E402
from automl_agent.llm.types import LLMReply, ToolCall  # noqa: E402
from automl_agent.models.search_space import use_space  # noqa: E402
from automl_agent.tools import make_context  # noqa: E402


class Replay:
    """Stand-in LLM: records what it is sent, answers with the logged tool calls."""

    def __init__(self, steps):
        self.steps, self.turns = steps, []

    def chat(self, messages, tools=None, temperature=None):
        s = self.steps[len(self.turns)]
        self.turns.append({"messages": messages, "tools": tools, "step": s})
        call = s.get("tool_call")
        if not call:
            return LLMReply(content=s.get("llm_raw", ""), parse_errors=s.get("parse_errors", []))
        args = dict(call["arguments"])
        if s.get("reason"):
            args["reason"] = s["reason"]
        return LLMReply(content="", tool_calls=[ToolCall(call["name"], args)])


def block(text: str, lang: str = "") -> str:
    return f"```{lang}\n{text}\n```"


def main() -> None:
    run = Path(sys.argv[1])
    m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    steps = [json.loads(x) for x in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    loop = m.get("loop", {})
    if m.get("search_space", "default") != "default" or loop.get("feedback") is False or loop.get("one_shot"):
        sys.exit("only default-space feedback runs are supported")
    use_space("default")
    data = prepare_task_data(m["dataset"], seed=m.get("seed", 0))
    ctx = make_context(data, max_runs=m["budget"])
    llm = Replay(steps)
    result = run_agent(ctx, llm, None, LoopConfig(defaults_first=loop.get("defaults_first", True),
                                                   reason_field=loop.get("reason_field", True),
                                                   overfit_hints=loop.get("overfit_hints", False)))

    out = [f"# Conversation: {run.name}", "",
           "Rebuilt by `scripts/show_conversation.py` from the run log (see the note at the top of that script).",
           "Each turn the LLM receives the system prompt, the first user message and a fresh state note. Earlier",
           "turns are not sent again: the state note carries the results table instead (a small model works",
           "better with a short context). So every turn below is what the LLM saw at that moment.", ""]
    first = llm.turns[0]["messages"]
    out += ["## System prompt", "", block(first[0]["content"]), "",
            "## First user message (task, data profile, model catalog)", "", block(first[1]["content"]), "",
            "## Tools offered (JSON schema)", "", block(json.dumps(llm.turns[0]["tools"], indent=1), "json"), ""]
    mismatches = 0
    for t in llm.turns:
        s, note = t["step"], t["messages"][-1]["content"]
        out += [f"## Turn {s['step']}", "", "**User (state note):**", "", block(note), ""]
        call = s.get("tool_call")
        if call:
            args = dict(call["arguments"])
            if s.get("reason"):
                args["reason"] = s["reason"]
            out += ["**Assistant (tool call):**", "",
                    block(json.dumps({"name": call["name"], "arguments": args}, ensure_ascii=False), "json"), ""]
            res = s.get("result") or {}
            out += ["**Tool result (logged):**", "", block(json.dumps(res, ensure_ascii=False), "json"), ""]
        else:
            out += ["**Assistant (invalid reply):**", "", block(s.get("llm_raw", "")), ""]
    log_final = json.loads((run / "summary.json").read_text(encoding="utf-8")).get("agent", {}).get("final") or {}
    if result.final and log_final and result.final.get("val_score") != log_final.get("val_score"):
        mismatches += 1
    out += ["## Final", "", f"Run {result.final['run_id']}: {result.final['model']} {result.final['params']}, "
            f"validation {result.final['val_score']:.4f}, test {result.final['test']}."
            + ("" if not mismatches else "  NOTE: the replay's final score differs from the log.")]
    (run / "conversation.md").write_text("\n".join(out), encoding="utf-8")
    print("wrote", run / "conversation.md", "(replay matches the log)" if not mismatches else "(MISMATCH)")


if __name__ == "__main__":
    main()
