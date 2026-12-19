"""Full experiment on all 10 datasets, resumable: runs whatever is missing from results/experiments.csv.

  python scripts/run_full.py                 # everything, in priority order (budget 20 last)
  python scripts/run_full.py --max-budget 10 # skip budget 20
  python scripts/run_full.py --dry-run       # list what is still missing

Default settings (defaults-first on, reason field on, no hints). Agents: temperature 0.7, LLM seeds 0-2.
Random search: search seeds 0-4. Tags:
  full-one-shot     budget 1, prompt says there is one run (--one-shot)
  full-agent        same default prompt, budgets 1 (zero-shot), 3, 5, 10, 20
  full-no-feedback  agent that never sees scores, budgets 10, 20
  full-random       random search, budgets 1, 3, 5, 10, 20
Each finished run writes its manifest and row at once, so an interrupted run loses at most one run.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from automl_agent.data import list_datasets  # noqa: E402
from automl_agent.experiments.table import TABLE_PATH  # noqa: E402

PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
LLM_SEEDS = (0, 1, 2)
AGENT_FLAGS = ["--temperature", "0.7"]


def plan(max_budget: int) -> list[tuple[str, str, int, int | None, list[str]]]:
    """(tag, dataset, budget, llm seed or None for random, extra flags), in priority order."""
    ds = list_datasets()
    jobs = []
    jobs += [("full-one-shot", d, 1, s, ["--one-shot"]) for s in LLM_SEEDS for d in ds]
    for b in (1, 3, 5):
        jobs += [("full-agent", d, b, s, []) for s in LLM_SEEDS for d in ds]
    jobs += [("full-random", d, b, None, []) for b in (1, 3, 5) for d in ds]
    for b in (10, 20):
        jobs += [(tag, d, b, s, flags) for s in LLM_SEEDS for d in ds
                 for tag, flags in (("full-agent", []), ("full-no-feedback", ["--no-feedback"]))]
        jobs += [("full-random", d, b, None, []) for d in ds]
    return [j for j in jobs if j[2] <= max_budget]


def done(table: pd.DataFrame, tag: str, dataset: str, budget: int, seed: int | None) -> bool:
    x = table[(table["tag"] == tag) & (table["dataset"] == dataset) & (table["budget"] == budget)]
    if seed is None:
        return len(x) >= 5
    return bool((x["llm_seed"] == seed).any())


def command(tag, dataset, budget, seed, flags) -> list[str]:
    if seed is None:
        return [PY, str(ROOT / "scripts" / "run_random_search.py"), "--dataset", dataset, "--budget", str(budget),
                "--tag", tag]
    return [PY, str(ROOT / "scripts" / "run_agent.py"), "--dataset", dataset, "--budget", str(budget), "--tag", tag,
            "--llm-seed", str(seed), *AGENT_FLAGS, *flags]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-budget", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jobs = plan(args.max_budget)
    t0 = time.time()
    for i, job in enumerate(jobs, 1):
        table = pd.read_csv(TABLE_PATH) if TABLE_PATH.exists() else pd.DataFrame(
            columns=["tag", "dataset", "budget", "llm_seed"])
        if done(table, *job[:4]):
            continue
        tag, dataset, budget, seed, _ = job
        label = f"[{i}/{len(jobs)}] {tag} {dataset} b{budget}" + (f" seed{seed}" if seed is not None else "")
        if args.dry_run:
            print("missing", label)
            continue
        print(f"{time.strftime('%H:%M:%S')} {label} (elapsed {(time.time() - t0) / 60:.0f} min)", flush=True)
        r = subprocess.run(command(*job), cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        if r.returncode != 0:
            print(f"  FAILED (exit {r.returncode}): {r.stderr.strip().splitlines()[-1:]}", flush=True)
    print(f"{time.strftime('%H:%M:%S')} all done in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
