"""CLI: random search baseline on one dataset, recorded like an agent run (manifest + experiments.csv).

Usage:
  python scripts/run_random_search.py --dataset sonar --budget 20 --search-seeds 0 1 2 3 4 --tag random-search
Each search seed is one run folder and one row in results/experiments.csv. The data split
seed (--seed) is the same as for the agent runs.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from automl_agent.agent import RunLogger  # noqa: E402
from automl_agent.baselines.random_search import run_random_search  # noqa: E402
from automl_agent.data import list_datasets, prepare_task_data  # noqa: E402
from automl_agent.evaluation.agent_scoring import score_val_and_test  # noqa: E402
from automl_agent.evaluation.scoring_config import load_scoring_config  # noqa: E402
from automl_agent.experiments.git_info import git_state  # noqa: E402
from automl_agent.experiments.manifest import build_manifest, write_manifest  # noqa: E402
from automl_agent.experiments.table import build_table  # noqa: E402
from automl_agent.models.search_space import use_space  # noqa: E402
from automl_agent.reference import load_reference  # noqa: E402
from automl_agent.tools import make_context  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list_datasets())
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0, help="data split seed (same as the agent runs)")
    ap.add_argument("--search-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="random-search")
    ap.add_argument("--search-space", choices=["default", "wide"], default="default")
    args = ap.parse_args()

    use_space(args.search_space)
    data = prepare_task_data(args.dataset, seed=args.seed)
    ref = load_reference()
    git = git_state()
    for s in args.search_seeds:
        ctx = make_context(data, max_runs=args.budget)
        logger = RunLogger(f"{args.dataset}_seed{args.seed}_random{s}" + ("_wide" if args.search_space == "wide" else ""))
        result = run_random_search(ctx, s, logger)
        summary = {"dataset": args.dataset, "seed": args.seed, "budget": args.budget, "llm": "none",
                   "search_seed": s, "agent": result}
        final = result["final"]
        if final:
            test = (final.get("test") or {}).get(ref.primary_metric(args.dataset))
            sc = score_val_and_test(ref, args.dataset, final["model"], final["val_score"], test)
            summary["score"] = asdict(sc["val"])
            summary["score_test"] = asdict(sc["test"])
        logger.summary(summary)
        m = build_manifest(tag=args.tag, dataset=args.dataset, seed=args.seed, budget=args.budget,
                           llm={"backend": "none", "model": "random_search"}, system_prompt=None,
                           loop={"strategy": "random_search", "search_seed": s, "defaults_first": False,
                                 "overfit_hints": False, "reason_field": False, "feedback": True},
                           scoring={"val": asdict(load_scoring_config()),
                                    "test": asdict(load_scoring_config(split="test"))},
                           git=git, summary=summary, notes=f"random search, search seed {s}",
                           search_space=args.search_space)
        write_manifest(logger.dir, m)
        vs, ts = summary.get("score", {}), summary.get("score_test", {})
        print(f"{args.dataset} search seed {s}: {final and final['model']} val {vs.get('agent_score', 0):.4f} "
              f"({vs.get('points', 0):.2f}) test {ts.get('agent_score', 0):.4f} ({ts.get('points', 0):.2f}) "
              f"draws {result['steps']} repeats {result['repeats']}")
    build_table()


if __name__ == "__main__":
    main()
