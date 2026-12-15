"""Tests for the agent loop with a scripted fake LLM (no model needed)."""
import json

import pytest

from automl_agent.agent import LoopConfig, RunLogger, run_agent
from automl_agent.data import prepare_task_data
from automl_agent.llm.tool_call_parser import parse_reply
from automl_agent.tools import make_context


class ScriptedLLM:
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None, temperature=None):
        self.seen.append(messages)
        text = self.replies.pop(0) if self.replies else "I give up."
        return parse_reply(text)


def call(name, **args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


@pytest.fixture(scope="module")
def data():
    return prepare_task_data("sonar")


def test_agent_trains_then_finishes(data, tmp_path):
    llm = ScriptedLLM([call("train_model", model="knn"), call("train_model", model="logistic_regression"),
                       call("finish", run_id=1)])
    ctx = make_context(data, max_runs=5)
    res = run_agent(ctx, llm, RunLogger("t", root=tmp_path))
    assert res.finished_by == "agent" and res.final["run_id"] == 1 and res.models_tried == ["knn", "logistic_regression"]
    lines = (next(tmp_path.iterdir()) / "steps.jsonl").read_text().splitlines()
    assert len(lines) == 3


def test_budget_out_then_auto_finish(data):
    llm = ScriptedLLM([call("train_model", model="knn"), call("train_model", model="svm"), "no tool here"])
    ctx = make_context(data, max_runs=2)
    res = run_agent(ctx, llm)
    assert res.finished_by == "auto" and ctx.budget.used == 2 and res.final is not None


def test_invalid_replies_stop_the_loop(data):
    llm = ScriptedLLM(["hello"] * 10)
    res = run_agent(make_context(data, max_runs=5), llm, cfg=LoopConfig(max_consecutive_failures=3))
    assert res.stop_reason == "too_many_invalid_replies" and res.finished_by == "failed" and res.steps == 3
    assert "not a valid tool call" in llm.seen[1][-1]["content"]


def test_errors_are_fed_back_and_context_stays_small(data):
    replies = [call("train_model", model="nope")] + [call("train_model", model="knn", params={"n_neighbors": k})
                                                     for k in (3, 5, 11, 21)]
    llm = ScriptedLLM(replies)
    run_agent(make_context(data, max_runs=4), llm, cfg=LoopConfig(window=2))
    tool_msgs = [m for m in llm.seen[1] if m["role"] == "tool"]
    assert "Unknown model" in tool_msgs[-1]["content"] and "Unknown model" in llm.seen[1][-1]["content"]
    assert max(sum(m["role"] == "tool" for m in msgs) for msgs in llm.seen) <= 2


def test_default_window_keeps_only_results_table(data):
    llm = ScriptedLLM([call("train_model", model="knn"), call("finish")])
    run_agent(make_context(data, max_runs=4), llm)
    last = llm.seen[1]
    assert [m["role"] for m in last] == ["system", "user", "user"] and "1. knn {} -> val" in last[-1]["content"]


def test_repeat_gets_correction(data):
    llm = ScriptedLLM([call("train_model", model="knn"), call("train_model", model="knn"), call("finish")])
    run_agent(make_context(data, max_runs=5), llm)
    assert "already in the results table" in llm.seen[2][-1]["content"]

def test_first_run_of_a_model_uses_defaults(data):
    llm = ScriptedLLM([call("train_model", model="knn", params={"n_neighbors": 41}),
                       call("train_model", model="knn", params={"n_neighbors": 41}), call("finish")])
    ctx = make_context(data, max_runs=5)
    run_agent(ctx, llm)
    first, second = ctx.history.runs[0], ctx.history.runs[1]
    assert first.params["n_neighbors"] == 5 and second.params["n_neighbors"] == 41
    assert "first run of knn always uses its default settings" in llm.seen[1][-1]["content"]


def test_defaults_first_can_be_turned_off(data):
    llm = ScriptedLLM([call("train_model", model="knn", params={"n_neighbors": 41}), call("finish")])
    ctx = make_context(data, max_runs=5)
    run_agent(ctx, llm, cfg=LoopConfig(defaults_first=False))
    assert ctx.history.runs[0].params["n_neighbors"] == 41


def test_no_overfit_hints_by_default(data):
    llm = ScriptedLLM([call("train_model", model="knn"), call("train_model", model="svm"), call("finish")])
    run_agent(make_context(data, max_runs=5), llm)
    text = json.dumps(llm.seen)
    assert "Overfit check" not in text and "simplify:" not in text
    assert "can indicate overfitting" in llm.seen[0][0]["content"]


def test_overfit_hints_ablation_flag(data):
    llm = ScriptedLLM([call("train_model", model="knn"), call("finish")])
    run_agent(make_context(data, max_runs=5), llm, cfg=LoopConfig(overfit_hints=True))
    assert "simplify:" in llm.seen[0][1]["content"] and "Overfit check" in llm.seen[0][0]["content"]


def test_random_search_uses_the_budget_and_finishes(data):
    from automl_agent.baselines.random_search import run_random_search
    ctx = make_context(data, max_runs=4)
    res = run_random_search(ctx, search_seed=1)
    assert ctx.budget.used == 4 and res["final"] is not None and ctx.finished
    again = run_random_search(make_context(data, max_runs=4), search_seed=1)
    assert again["final"]["run_id"] == res["final"]["run_id"]  # same seed, same draws


def test_no_feedback_agent_never_sees_scores(data):
    llm = ScriptedLLM([call("train_model", model="knn", reason="r"), call("finish"),
                       call("train_model", model="svm", reason="r"), call("train_model", model="knn",
                                                                           params={"n_neighbors": 11})])
    ctx = make_context(data, max_runs=3)
    res = run_agent(ctx, llm, cfg=LoopConfig(feedback=False))
    text = json.dumps(llm.seen)
    assert "val_score" not in text and "val 0." not in text and "Best:" not in text
    assert "scores are not shown" in text and "You will NOT see any scores" in llm.seen[0][0]["content"]
    assert ctx.budget.used == 3 and res.finished_by == "auto" and res.stop_reason == "budget_exhausted"
    assert res.final["val_score"] == max(r.val_score for r in ctx.history.successful())


def test_one_shot_agent_has_one_run_and_no_finish(data):
    llm = ScriptedLLM([call("finish"), call("train_model", model="svm", reason="r")])
    ctx = make_context(data, max_runs=1)
    res = run_agent(ctx, llm, cfg=LoopConfig(one_shot=True))
    assert "exactly ONE training run" in llm.seen[0][0]["content"]
    assert ctx.budget.used == 1 and res.final["model"] == "svm" and res.finished_by == "auto"
