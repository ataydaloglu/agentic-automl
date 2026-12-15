"""results/experiments.csv: one row per run, rebuilt from every results/runs/*/manifest.json.

Rebuilding (instead of appending) keeps the table consistent with the manifests,
so fixing or re-labelling a manifest and rebuilding is enough. The CSV is tracked in git.
"""
import json
from pathlib import Path
from typing import Any

import pandas as pd

from automl_agent.config import RESULTS

RUNS_DIR = RESULTS / "runs"
TABLE_PATH = RESULTS / "experiments.csv"

COLUMNS = ["run", "tag", "valid", "dataset", "llm", "llm_temperature", "llm_seed", "budget", "system_prompt", "overfit_hints", "defaults_first",
           "reason_field", "search_space", "seed", "chosen_model", "chosen_params", "val_score", "test_score",
           "val_tier", "val_points", "val_normalized", "test_tier", "test_points", "test_normalized", "n_models_tried", "tried_ref_best",
           "chose_correct_model", "finished_by", "stop_reason", "steps",
           "runs_used", "repeats", "invalid_replies", "seconds", "git_commit", "git_dirty", "backfilled", "notes"]


def manifest_row(run: str, m: dict[str, Any]) -> dict[str, Any]:
    r = m.get("results") or {}
    vs, ts = r.get("val_scoring") or {}, r.get("test_scoring") or {}
    git = m.get("git") or {}
    return {
        "run": run, "tag": m.get("tag"), "valid": m.get("valid"), "dataset": m.get("dataset"),
        "llm": (m.get("llm") or {}).get("model"), "llm_temperature": (m.get("llm") or {}).get("temperature"),
        "llm_seed": (m.get("llm") or {}).get("seed"), "budget": m.get("budget"),
        "system_prompt": (m.get("system_prompt") or {}).get("hash"), "overfit_hints": m.get("overfit_hints"),
        "defaults_first": (m.get("loop") or {}).get("defaults_first"), "reason_field": m.get("reason_field"),
        "search_space": m.get("search_space", "default"),
        "seed": m.get("seed"), "chosen_model": r.get("chosen_model"),
        "chosen_params": json.dumps(r.get("chosen_params"), separators=(",", ":")) if r.get("chosen_params") else "",
        "val_score": r.get("val_score"), "test_score": ts.get("agent_score"),
        "val_tier": vs.get("tier"), "val_points": vs.get("points"), "val_normalized": vs.get("normalized"),
        "test_tier": ts.get("tier"), "test_points": ts.get("points"), "test_normalized": ts.get("normalized"),
        "n_models_tried": len(r.get("models_tried") or []),
        "tried_ref_best": (vs.get("best_model") in (r.get("models_tried") or [])) if vs else None,
        "chose_correct_model": vs.get("correct_model"),
        "finished_by": r.get("finished_by"), "stop_reason": r.get("stop_reason"), "steps": r.get("steps"),
        "runs_used": r.get("runs_used"), "repeats": r.get("repeats"), "invalid_replies": r.get("invalid_replies"),
        "seconds": r.get("seconds"), "git_commit": git.get("commit"), "git_dirty": git.get("dirty"),
        "backfilled": m.get("backfilled"), "notes": m.get("notes", ""),
    }


def build_table(runs_dir: Path = RUNS_DIR, path: Path = TABLE_PATH) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.exists() else []:
        mf = d / "manifest.json"
        if mf.exists():
            rows.append(manifest_row(d.name, json.loads(mf.read_text(encoding="utf-8"))))
    df = pd.DataFrame(rows, columns=COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
