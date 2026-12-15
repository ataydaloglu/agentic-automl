"""Tests for run manifests, the prompt store and the experiments table."""
import json

from automl_agent.agent import LoopConfig
from automl_agent.experiments import prompt_store
from automl_agent.experiments.manifest import build_manifest, loop_block, write_manifest
from automl_agent.experiments.table import build_table
from automl_agent.llm import prompts

SUMMARY = {"agent": {"final": {"model": "svm", "params": {"C": 1.0}, "val_score": 0.84, "test": {"r2": 0.86},
                               "runs_used": 20},
                     "finished_by": "agent", "stop_reason": "agent_finished", "steps": 25, "llm_failures": 0,
                     "repeats": 3, "seconds": 100.0, "models_tried": ["svm"]},
           "score": {"agent_score": 0.84, "best_model": "svm", "best_score": 0.84, "correct_model": True,
                     "normalized": 1.0, "tier": "beat_best", "points": 1.0},
           "score_test": {"agent_score": 0.86, "best_model": "svm", "best_score": 0.86, "correct_model": True,
                          "normalized": 1.0, "tier": "beat_best", "points": 1.0}}


def _manifest(tmp_path, monkeypatch, hints=False, tag="t"):
    monkeypatch.setattr(prompt_store, "PROMPTS_DIR", tmp_path / "prompts")
    cfg = LoopConfig(overfit_hints=hints)
    return build_manifest(tag=tag, dataset="kin8nm", seed=0, budget=20,
                          llm={"backend": "ollama", "model": "qwen3:4b-instruct"},
                          system_prompt=prompts.system_prompt(20, hints), loop=loop_block(cfg), scoring={},
                          git={"commit": "abc", "dirty": False}, summary=SUMMARY)


def test_manifest_has_the_main_fields_and_stores_the_prompt(tmp_path, monkeypatch):
    m = _manifest(tmp_path, monkeypatch)
    assert m["llm"]["model"] == "qwen3:4b-instruct" and m["budget"] == 20 and m["overfit_hints"] is False
    assert m["loop"]["defaults_first"] is True and m["results"]["chosen_model"] == "svm"
    assert m["results"]["test_scoring"]["points"] == 1.0
    text = (tmp_path / "prompts" / f"{m['system_prompt']['hash']}.txt").read_text(encoding="utf-8")
    assert text == prompts.system_prompt(20, False)


def test_prompt_hash_differs_with_hints(tmp_path, monkeypatch):
    a = _manifest(tmp_path, monkeypatch, hints=False)["system_prompt"]["hash"]
    b = _manifest(tmp_path, monkeypatch, hints=True)["system_prompt"]["hash"]
    assert a != b and len(list((tmp_path / "prompts").iterdir())) == 2


def test_table_has_one_row_per_manifest(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    for name, tag in (("r1", "no-hints"), ("r2", "hints")):
        (runs / name).mkdir(parents=True)
        write_manifest(runs / name, _manifest(tmp_path, monkeypatch, tag=tag))
    (runs / "no_manifest").mkdir()
    df = build_table(runs, tmp_path / "experiments.csv")
    assert list(df["tag"]) == ["no-hints", "hints"] and list(df["test_points"]) == [1.0, 1.0]
    assert json.loads(df["chosen_params"][0]) == {"C": 1.0}


def test_prompt_variants_match_stored_prompts():
    from automl_agent.experiments.prompt_store import prompt_hash
    cases = {"28e66511f0": dict(defaults_first=False, reason_field=False, gap_text="fixed_rule"),
             "4647ed88d8": dict(reason_field=False, gap_text="fixed_rule"),
             "c1e930028f": dict(overfit_hints=True),
             "ee6ac58416": dict()}
    for h, kw in cases.items():
        assert prompt_hash(prompts.system_prompt(20, **kw)) == h, kw


def test_no_reason_schema_matches_old_one(tmp_path):
    from automl_agent.agent.loop import _without_reason
    from automl_agent.tools.schemas import tool_schemas
    s = {x["function"]["name"]: x["function"]["parameters"] for x in _without_reason(tool_schemas("regression"))}
    assert "reason" not in s["train_model"]["properties"] and s["train_model"]["required"] == ["model"]
    assert "reason" not in s["finish"]["properties"]
