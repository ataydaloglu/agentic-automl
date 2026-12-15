"""One-off: write manifest.json for the runs made on 2026-12-15 before manifests existed.

Each run folder is assigned to an experiment group by its start time; the group says
which commit's code (and so which system prompt) it ran with and which loop features
were on. Settings are reconstructed, so every manifest is marked backfilled=true and
git.dirty is unknown. Scores are recomputed with today's scoring rules (val and test),
so all rows of experiments.csv are comparable.

Usage: python scripts/backfill_experiments.py   (skips runs that already have a manifest)
"""
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from automl_agent.evaluation.agent_scoring import score_val_and_test  # noqa: E402
from automl_agent.evaluation.scoring_config import load_scoring_config  # noqa: E402
from automl_agent.experiments.manifest import build_manifest, write_manifest  # noqa: E402
from automl_agent.experiments.table import RUNS_DIR, build_table  # noqa: E402
from automl_agent.reference import load_reference  # noqa: E402

LLM_05B = {"backend": "transformers", "model": "Qwen/Qwen2.5-0.5B-Instruct", "temperature": 0.2,
           "max_new_tokens": 1024, "think": False}
LLM_QWEN3 = {"backend": "ollama", "model": "qwen3:4b-instruct", "temperature": 0.2, "max_new_tokens": 1024,
             "think": False, "num_ctx": 8192}
LOOP_BASE = {"max_steps": None, "max_consecutive_failures": 5, "max_consecutive_repeats": 6, "window": 0,
             "repeat_temperature": 0.9, "agent_tools": ["train_model", "finish"]}

# (start, end) are run-folder time stamps (local time), inclusive
GROUPS = [
    {"tag": "0.5b-dev", "start": "151945", "end": "152428", "llm": LLM_05B, "commit": "44d0ef3",
     "loop": {"defaults_first": False, "overfit_hints": False, "reason_field": False}, "valid": False,
     "notes": "development runs while the loop and its limits were still being changed; not comparable"},
    {"tag": "0.5b-baseline", "start": "152659", "end": "152850", "llm": LLM_05B, "commit": "44d0ef3",
     "loop": {"defaults_first": False, "overfit_hints": False, "reason_field": False}},
    {"tag": "qwen3-baseline", "start": "162657", "end": "163215", "llm": LLM_QWEN3, "commit": "eea41c1",
     "loop": {"defaults_first": False, "overfit_hints": False, "reason_field": False}},
    {"tag": "qwen3-defaults-first", "start": "163929", "end": "164636", "llm": LLM_QWEN3, "commit": "544bfe6",
     "loop": {"defaults_first": True, "overfit_hints": False, "reason_field": False}},
    {"tag": "qwen3-reason-hints-broken", "start": "172239", "end": "172514", "llm": LLM_QWEN3, "commit": "cc44ffa",
     "loop": {"defaults_first": True, "overfit_hints": True, "reason_field": True}, "valid": False,
     "notes": "schema bug: params not required, so the LLM sent no params after the first runs; invalid"},
    {"tag": "qwen3-reason-hints", "start": "172817", "end": "173445", "llm": LLM_QWEN3, "commit": "cc44ffa",
     "loop": {"defaults_first": True, "overfit_hints": True, "reason_field": True}},
    {"tag": "qwen3-no-hints", "start": "183804", "end": "184523", "llm": LLM_QWEN3, "commit": "8702189",
     "loop": {"defaults_first": True, "overfit_hints": False, "reason_field": True}},
]


def prompt_at(commit: str, budget: int, hints: bool) -> str:
    """The system prompt text as it was in prompts.py at `commit`."""
    src = subprocess.run(["git", "show", f"{commit}:src/automl_agent/llm/prompts.py"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    mod = ModuleType("old_prompts")
    exec(compile(src, f"prompts@{commit}", "exec"), mod.__dict__)
    if hasattr(mod, "system_prompt"):
        return mod.system_prompt(budget, hints)
    return mod.SYSTEM_PROMPT.format(budget=budget)


def group_for(run_name: str) -> dict | None:
    stamp = run_name.split("_")[0].split("-")[1]
    return next((g for g in GROUPS if g["start"] <= stamp <= g["end"]), None)


def main() -> None:
    ref = load_reference()
    scoring = {"val": asdict(load_scoring_config()), "test": asdict(load_scoring_config(split="test"))}
    done = skipped = 0
    for d in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()):
        if (d / "manifest.json").exists() or not (d / "summary.json").exists():
            continue
        g = group_for(d.name)
        if g is None:
            print("no group for", d.name)
            skipped += 1
            continue
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        final = (summary.get("agent") or {}).get("final")
        if final:  # rescore with today's rules
            test = (final.get("test") or {}).get(ref.primary_metric(summary["dataset"]))
            sc = score_val_and_test(ref, summary["dataset"], final["model"], final["val_score"], test)
            summary["score"] = asdict(sc["val"])
            if "test" in sc:
                summary["score_test"] = asdict(sc["test"])
        stamp = d.name.split("_")[0]
        created = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}"
        loop = {**LOOP_BASE, **g["loop"]}
        m = build_manifest(
            tag=g["tag"], dataset=summary["dataset"], seed=summary["seed"], budget=summary["budget"], llm=g["llm"],
            system_prompt=prompt_at(g["commit"], summary["budget"], g["loop"]["overfit_hints"]), loop=loop,
            scoring=scoring, git={"commit": g["commit"], "dirty": None}, summary=summary, created_at=created,
            notes=g.get("notes", "settings reconstructed from time and git history"),
            valid=g.get("valid", True), backfilled=True)
        write_manifest(d, m)
        done += 1
    df = build_table()
    print(f"backfilled {done} runs, skipped {skipped}; experiments.csv has {len(df)} rows")


if __name__ == "__main__":
    main()
