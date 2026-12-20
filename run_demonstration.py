"""Interactive demonstration: asks for the data, the method and the budget, then runs like scripts/demo.py.

  python run_demonstration.py

Questions:
  1. your own CSV or one of the ten ready datasets (picked by number)
  2. the method: agent loop, random search, or zero-shot (one answer, one training)
  3. the budget (number of trainings; zero-shot always uses 1)
Then the chosen method runs, the final model is refit on the train split, saved as model.joblib,
its test score is shown and a few test rows the method never saw are predicted.
Like scripts/demo.py, these runs write no manifest, so they do not appear in results/experiments.csv.
"""
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from demo import PrintingLogger, load_data, show_predictions  # noqa: E402

from automl_agent.agent import LoopConfig, run_agent  # noqa: E402
from automl_agent.baselines.random_search import run_random_search  # noqa: E402
from automl_agent.data import get_spec, list_datasets  # noqa: E402
from automl_agent.reference import load_reference  # noqa: E402
from automl_agent.serving import ModelBundle, original_test_table, report_lines, score_report  # noqa: E402
from automl_agent.tools import make_context  # noqa: E402

METHODS = [("agent", "Agent loop (the LLM tries models, sees the scores and decides)"),
           ("random", "Random search (models and settings drawn at random)"),
           ("zero-shot", "Zero-shot (the LLM gives one answer, one training)")]


def ask(question: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    while True:
        answer = input(f"{question}{suffix}: ").strip().strip('"')
        if answer or default is not None:
            return answer or default
        print("  Please type an answer.")


def choose(question: str, options: list[str], default: int = 1) -> int:
    """Shows numbered options and returns the chosen index (0-based)."""
    print(question)
    for i, text in enumerate(options, 1):
        print(f"  {i}. {text}")
    while True:
        answer = ask("Your choice (number)", str(default))
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return int(answer) - 1
        print(f"  Please type a number from 1 to {len(options)}.")


def ask_budget(default: int = 10) -> int:
    while True:
        answer = ask("Budget: how many trainings may it use?", str(default))
        if answer.isdigit() and int(answer) >= 1:
            return int(answer)
        print("  Please type a whole number of at least 1.")


def ask_data() -> SimpleNamespace:
    args = SimpleNamespace(dataset=None, csv=None, target=None, task=None, seed=0)
    if choose("\nWhich data?", ["One of the ready datasets", "My own CSV file"]) == 0:
        names = list_datasets()
        labels = [f"{n:<24} ({get_spec(n).task})" for n in names]
        args.dataset = names[choose("\nReady datasets:", labels)]
    else:
        while True:
            path = Path(ask("\nPath of the CSV file, or a folder with one CSV (target = last column)", "my_data"))
            if not path.is_absolute():
                path = ROOT / path
            if path.exists():
                args.csv = str(path)
                break
            print(f"  Not found: {path}")
    return args


def run_method(method: str, data, budget: int, name: str):
    """Runs the method on a fresh context; returns (ctx, logger, result dict, label)."""
    ctx = make_context(data, max_runs=budget)
    logger = PrintingLogger(f"demo_{method.replace('-', '_')}_{name}_seed0")
    if method == "random":
        print(f"\n=== Random search is working (budget {budget} trainings)")
        res = run_random_search(ctx, search_seed=0, logger=logger)
        return ctx, logger, res, "random search", None
    from automl_agent.llm import load_llm_settings, make_backend
    settings = load_llm_settings()
    llm = make_backend(settings)
    model_name = settings.ollama.model if settings.backend == "ollama" else settings.transformers.model
    cfg = LoopConfig(one_shot=method == "zero-shot")
    what = "zero-shot: one answer, one training" if method == "zero-shot" else f"budget {budget} trainings"
    print(f"\n=== The agent is working ({model_name}, {what})")
    res = asdict(run_agent(ctx, llm, logger, cfg))
    return ctx, logger, res, ("the zero-shot agent" if method == "zero-shot" else "the agent"), model_name


def main() -> None:
    print("=== Agentic AutoML demonstration\n")
    args = ask_data()
    method = METHODS[choose("\nWhich method?", [text for _, text in METHODS])][0]
    budget = 1 if method == "zero-shot" else ask_budget()
    if method == "zero-shot":
        print("Zero-shot always uses a budget of 1.")

    data = load_data(args)
    name = data.dataset_name
    print(f"\n=== Data: {name} ({data.task}), {len(data.X_train) + len(data.X_test)} rows, "
          f"{data.X_train.shape[1]} features")
    print(f"Split: train {len(data.X_train)} rows (validation scores come from 5-fold CV on these), "
          f"test {len(data.X_test)} rows (never shown to the method)")

    ctx, logger, res, who, model_name = run_method(method, data, budget, name)
    f = res.get("final")
    if not f or ctx.final_pipeline is None:
        print("No working model was produced.")
        return
    logger.summary({"dataset": name, "seed": 0, "budget": budget, "method": method, "llm": model_name,
                    "demo": True, "result": {k: v for k, v in res.items() if k != "best_curve"}})

    bundle = ModelBundle.from_task(ctx.final_pipeline, data, dataset=name, model=f["model"], params=f["params"],
                                   val_score=f["val_score"], test=f["test"], run_dir=str(logger.dir),
                                   llm=model_name or "none (random search)")
    path = bundle.save(logger.dir / "model.joblib")
    print(f"\n=== Choice of {who}: {f['model']} {f['params']}")
    print(f"Validation score (CV): {f['val_score']:.4f}  |  {f['runs_used']} trainings, "
          f"models tried: {', '.join(res['models_tried'])}")
    print(f"Model saved: {path}")

    ref_best = load_reference().best(args.dataset, split="test") if args.dataset else None
    print("\n=== Overall performance")
    for line in report_lines(score_report(bundle, data), data.task, bundle.target_name, ref_best):
        print(line.replace("(agent ", f"({method} " if method != "agent" else "(agent "))

    X_test, y_test = original_test_table(data, bundle)
    print("\n=== Single predictions: 3 test rows the method never saw")
    show_predictions(bundle, X_test.head(3), y_test[:3])
    print(f"Predict other data: python scripts/predict.py --model \"{path}\" --csv new.csv")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
