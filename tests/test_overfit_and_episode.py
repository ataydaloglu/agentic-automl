"""Tests for the overfit check, the reason field and the episode file."""
import json

from automl_agent.agent import RunLogger, run_agent
from automl_agent.agent.overfit import overfit_note
from automl_agent.data import prepare_task_data
from automl_agent.llm.tool_call_parser import parse_reply
from automl_agent.tools import make_context


def row(i, model, val, gap):
    return {"run_id": i, "model": model, "val": val, "gap": gap}


def test_gap_growing_while_val_falls_is_flagged():
    note = overfit_note([row(1, "xgboost", 0.85, 0.10), row(2, "xgboost", 0.83, 0.20)])
    assert "overfits MORE" in note and "lower max_depth" in note


def test_simpler_and_better_is_praised():
    note = overfit_note([row(1, "extra_trees", 0.85, 0.15), row(2, "extra_trees", 0.86, 0.10)])
    assert "HELPED" in note


def test_small_changes_say_nothing():
    assert overfit_note([row(1, "knn", 0.80, 0.10), row(2, "knn", 0.801, 0.105)]) is None
    assert overfit_note([]) is None


def test_first_run_compared_with_other_models():
    rows = [row(1, "ridge", 0.6, 0.01), row(2, "svm", 0.8, 0.05), row(3, "random_forest", 0.7, 0.30)]
    note = overfit_note(rows)
    assert "far above other models" in note and "min_samples_leaf" in note
    assert overfit_note(rows[:2] + [row(3, "random_forest", 0.7, 0.08)]) is None


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, tools=None, temperature=None):
        return parse_reply(self.replies.pop(0) if self.replies else "")


def call(name, **args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


def test_reason_is_logged_and_episode_written(tmp_path):
    data = prepare_task_data("sonar")
    llm = ScriptedLLM([call("train_model", model="knn", reason="start with a simple baseline"),
                       call("finish", reason="knn is the only run")])
    logger = RunLogger("t", root=tmp_path)
    res = run_agent(make_context(data, max_runs=3), llm, logger)
    assert res.finished_by == "agent"  # the reason did not break the tool calls
    steps = [json.loads(l) for l in (logger.dir / "steps.jsonl").read_text().splitlines()]
    assert steps[0]["reason"] == "start with a simple baseline" and "reason" not in steps[0]["tool_call"]["arguments"]
    logger.summary({"dataset": "sonar", "seed": 0, "budget": 3, "llm": "scripted", "agent": {"final": res.final}})
    ep = (logger.dir / "episode.md").read_text(encoding="utf-8")
    assert "start with a simple baseline" in ep and "train knn {}" in ep and "## Final" in ep
