"""manifest.json: everything needed to know how a run was set up and what it produced.

Written next to steps.jsonl / summary.json in results/runs/<run>/. The main fields
answer: which LLM, how many runs (budget), which system prompt, were overfit
hints on, and the results. Harness-side only (names the dataset).
"""
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from automl_agent.experiments.prompt_store import save_prompt

MANIFEST_VERSION = 1


def llm_block(settings) -> dict[str, Any]:
    """Settings of an LLMSettings object, for the backend in use."""
    backend = settings.backend
    model = settings.ollama.model if backend == "ollama" else settings.transformers.model
    block = {"backend": backend, "model": model, "temperature": settings.temperature,
             "max_new_tokens": settings.max_new_tokens, "think": settings.think, "seed": settings.seed}
    if backend == "ollama":
        block["num_ctx"] = settings.ollama.num_ctx
    return block


def results_block(summary: dict[str, Any]) -> dict[str, Any]:
    agent = summary.get("agent") or {}
    final = agent.get("final") or {}
    out = {"finished_by": agent.get("finished_by"), "stop_reason": agent.get("stop_reason"),
           "steps": agent.get("steps"), "invalid_replies": agent.get("llm_failures"),
           "repeats": agent.get("repeats"), "seconds": agent.get("seconds"),
           "models_tried": agent.get("models_tried"),
           "chosen_model": final.get("model"), "chosen_params": final.get("params"),
           "runs_used": final.get("runs_used"), "val_score": final.get("val_score"),
           "test_scores": final.get("test")}
    for key, name in (("score", "val"), ("score_test", "test")):
        sc = summary.get(key)
        if sc:
            out[f"{name}_scoring"] = {k: sc[k] for k in ("agent_score", "best_model", "best_score", "correct_model",
                                                         "normalized", "tier", "points")}
    return out


def build_manifest(*, tag: str, dataset: str, seed: int, budget: int, llm: dict[str, Any], system_prompt: str,
                   loop: dict[str, Any], scoring: dict[str, Any], git: dict[str, Any], summary: dict[str, Any],
                   created_at: str | None = None, notes: str = "", valid: bool = True,
                   backfilled: bool = False, search_space: str = "default") -> dict[str, Any]:
    return {
        "manifest_version": MANIFEST_VERSION,
        "tag": tag, "valid": valid, "notes": notes, "backfilled": backfilled,
        "created_at": created_at or datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset, "seed": seed,
        # the fields asked for first
        "llm": llm,
        "budget": budget,
        "system_prompt": ({"hash": (h := save_prompt(system_prompt)), "file": f"results/prompts/{h}.txt"}
                          if system_prompt else {"hash": None, "file": None}),  # None: no LLM (baselines)
        "overfit_hints": bool(loop.get("overfit_hints", False)),
        "results": results_block(summary),
        # everything else that shapes the run
        "loop": loop,
        "reason_field": bool(loop.get("reason_field", True)),
        "search_space": search_space,
        "scoring": scoring,
        "git": git,
    }


def write_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
    path = run_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path


def loop_block(cfg) -> dict[str, Any]:
    d = asdict(cfg)
    d["agent_tools"] = list(d.get("agent_tools", []))
    d.setdefault("reason_field", True)
    return d
