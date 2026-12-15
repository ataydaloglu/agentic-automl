"""CLI: run the agent on one dataset and score its final choice against the reference.

Usage:
  python scripts/run_agent.py --dataset sonar --budget 20
  python scripts/run_agent.py --dataset kin8nm --budget 10 --seed 0 --backend ollama

The dataset name is only used here (harness side); the agent sees anonymous data.
Logs: results/runs/<time>_<dataset>_seed<k>_<llm>/ (steps.jsonl, summary.json, episode.md, manifest.json).
Every run is also a row in results/experiments.csv; --tag names the experiment it belongs to.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from automl_agent.agent import LoopConfig, RunLogger, run_agent  # noqa: E402
from automl_agent.agent.loop import system_prompt_for  # noqa: E402
from automl_agent.models.search_space import use_space  # noqa: E402
from automl_agent.data import list_datasets, prepare_task_data  # noqa: E402
from automl_agent.evaluation.agent_scoring import score_val_and_test  # noqa: E402
from automl_agent.evaluation.scoring_config import load_scoring_config  # noqa: E402
from automl_agent.experiments.git_info import git_state  # noqa: E402
from automl_agent.experiments.manifest import build_manifest, llm_block, loop_block, write_manifest  # noqa: E402
from automl_agent.experiments.table import build_table  # noqa: E402
from automl_agent.llm import load_llm_settings, make_backend  # noqa: E402
from automl_agent.reference import load_reference  # noqa: E402
from automl_agent.tools import make_context  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list_datasets())
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["transformers", "ollama"], default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--model", default=None,
                    help="override the model of the chosen backend, e.g. qwen3:4b-instruct or Qwen/Qwen2.5-0.5B-Instruct (default: configs/llm.yaml)")
    ap.add_argument("--think", action="store_true", help="let a thinking model reason before answering (Ollama)")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None, help="LLM sampling temperature (default: configs/llm.yaml)")
    ap.add_argument("--llm-seed", type=int, default=None, help="LLM sampling seed (Ollama), to repeat a run")
    ap.add_argument("--tag", default="default", help="experiment name for results/experiments.csv, e.g. no-hints")
    ap.add_argument("--notes", default="", help="free text stored in the manifest")
    ap.add_argument("--no-reason", action="store_true", help="do not ask for a reason with each call")
    ap.add_argument("--no-defaults-first", action="store_true", help="let the agent choose params on a first run")
    ap.add_argument("--gap-text", choices=["fixed_rule", "hints", "neutral"], default=None,
                    help="gap line of the system prompt (default: hints with --overfit-hints, else neutral)")
    ap.add_argument("--no-feedback", action="store_true",
                    help="experiment: the agent never sees scores; best config by val is picked at the end")
    ap.add_argument("--one-shot", action="store_true",
                    help="fair zero-shot: the prompt says there is exactly one training run (use with --budget 1)")
    ap.add_argument("--search-space", choices=["default", "wide"], default="default",
                    help="allowed param values; wide adds extreme/poor values (hard-setting experiment)")
    ap.add_argument("--overfit-hints", action="store_true",
                    help="ablation: give the agent interpreted overfit messages and simplify hints")
    args = ap.parse_args()

    use_space(args.search_space)
    data = prepare_task_data(args.dataset, seed=args.seed)
    ctx = make_context(data, max_runs=args.budget)
    settings = load_llm_settings(backend=args.backend, max_new_tokens=args.max_new_tokens,
                                 temperature=args.temperature, seed=args.llm_seed)
    settings.think = settings.think or args.think
    if args.model:
        if settings.backend == "ollama":
            settings.ollama.model = args.model
        else:
            settings.transformers.model = args.model
    llm = make_backend(settings)
    model_tag = settings.transformers.model.split("/")[-1] if settings.backend == "transformers" else settings.ollama.model
    logger = RunLogger(f"{args.dataset}_seed{args.seed}_{model_tag}"
                       + (f"_llmseed{args.llm_seed}" if args.llm_seed is not None else "") + ("_hints" if args.overfit_hints else "") + ("_wide" if args.search_space == "wide" else ""))
    git = git_state()  # before the run, so later edits do not change what is recorded
    cfg = LoopConfig(max_steps=args.max_steps, overfit_hints=args.overfit_hints, reason_field=not args.no_reason,
                     defaults_first=not args.no_defaults_first, gap_text=args.gap_text,
                     feedback=not args.no_feedback, one_shot=args.one_shot)
    result = run_agent(ctx, llm, logger, cfg)

    summary = {"dataset": args.dataset, "seed": args.seed, "budget": args.budget, "llm": model_tag, "overfit_hints": args.overfit_hints,
               "agent": asdict(result)}
    if result.final:
        ref = load_reference()
        test = (result.final.get("test") or {}).get(ref.primary_metric(args.dataset))
        scores = score_val_and_test(ref, args.dataset, result.final["model"], result.final["val_score"], test)
        summary["score"] = asdict(scores["val"])
        if "test" in scores:
            summary["score_test"] = asdict(scores["test"])
        print(f"Final: run {result.final['run_id']} {result.final['model']} {result.final['params']}")
        for split, s in scores.items():
            print(f"[{split}] agent {s.agent_score:.4f} | reference best {s.best_model} {s.best_score:.4f} | "
                  f"correct model: {s.correct_model} | normalized {s.normalized:.3f} | "
                  f"tier {s.tier} | points {s.points:.3f}")
    else:
        print("The agent did not produce any successful run.")
    print(f"finished_by={result.finished_by} stop={result.stop_reason} steps={result.steps} "
          f"invalid_replies={result.llm_failures} tools={result.tool_calls} models={result.models_tried} "
          f"time={result.seconds}s")
    logger.summary(summary)
    manifest = build_manifest(
        tag=args.tag, dataset=args.dataset, seed=args.seed, budget=args.budget, llm=llm_block(settings),
        system_prompt=system_prompt_for(cfg, args.budget), loop=loop_block(cfg),
        scoring={"val": asdict(load_scoring_config()), "test": asdict(load_scoring_config(split="test"))},
        git=git, summary=summary, notes=args.notes, search_space=args.search_space)
    write_manifest(logger.dir, manifest)
    build_table()
    print(f"Log: {logger.dir}  (tag {args.tag}, prompt {manifest['system_prompt']['hash']})")


if __name__ == "__main__":
    main()
