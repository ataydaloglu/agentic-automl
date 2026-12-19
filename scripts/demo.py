"""Demonstration: the agent picks a model for a dataset, the model is saved and predicts new points.

  python scripts/demo.py --dataset phoneme
  python scripts/demo.py --csv my_data                 # the one CSV in my_data/, target = last column
  python scripts/demo.py --csv data/my.csv --target price --task regression --budget 10
  python scripts/demo.py --dataset concrete_strength --row "cement=300,water=180"

Steps: train/val/test split (the agent only sees anonymous train data and CV scores) -> the agent
runs and each step is printed -> the final model is refit on the train split and saved as
model.joblib in the run folder -> its test score is shown in plain terms -> a few held-out test
rows (and an optional custom --row) are predicted in original column names, labels and units.
Demo runs write no manifest, so they do not appear in results/experiments.csv.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from automl_agent.agent import LoopConfig, RunLogger, run_agent  # noqa: E402
from automl_agent.data import list_datasets, prepare_task_data  # noqa: E402
from automl_agent.data.csv_loader import find_csv, read_user_csv  # noqa: E402
from automl_agent.data.task_data import task_data_from_frame  # noqa: E402
from automl_agent.llm import load_llm_settings, make_backend  # noqa: E402
from automl_agent.reference import load_reference  # noqa: E402
from automl_agent.serving import ModelBundle, original_test_table, parse_row, report_lines, score_report  # noqa: E402
from automl_agent.tools import make_context  # noqa: E402


class PrintingLogger(RunLogger):
    """Logs like RunLogger and prints one readable line per training."""

    def step(self, **record):
        super().step(**record)
        call, res = record.get("tool_call") or {}, record.get("result") or {}
        if call.get("name") == "finish":
            print(f"  -> agent finished: run {res.get('final_run_id')} chosen")
            return
        if res.get("status") != "ok":
            if call:
                print(f"  {record['step']:>2}. {call.get('name')}: error ({str(res.get('message', ''))[:70]})")
            return
        params = ", ".join(f"{k}={v}" for k, v in res["params"].items())
        tag = " (cached, no run used)" if res.get("cached") else ""
        print(f"  {record['step']:>2}. {res['model']:<22} val {res['val_score']:.4f}  train {res['train_score']:.4f}  "
              f"best {res['best_val_score_so_far']:.4f}  [{params}]{tag}")
        if record.get("reason"):
            print(f"      reason: {record['reason'][:150]}")


def load_data(args):
    if args.csv:
        path = find_csv(Path(args.csv))
        u = read_user_csv(path, args.target, args.task)
        print(f"=== File: {path}")
        for note in u.notes:
            print(f"  {note} (set --target / --task to change)")
        return task_data_from_frame(u.X, u.y, u.task, args.seed, name=path.stem, class_names=u.classes)
    return prepare_task_data(args.dataset, seed=args.seed)


def show_predictions(bundle: ModelBundle, X: pd.DataFrame, y_true=None, max_cols: int = 6) -> None:
    pred = bundle.predict(X)
    proba = bundle.predict_proba(X)
    for i, (idx, row) in enumerate(X.iterrows()):
        cols = ", ".join(f"{c}={row[c]:.4g}" if pd.api.types.is_number(row[c]) else f"{c}={row[c]}"
                         for c in list(X.columns)[:max_cols])
        more = f", ... (+{X.shape[1] - max_cols} columns)" if X.shape[1] > max_cols else ""
        print(f"  Input: {cols}{more}")
        p = pred[i]
        line = f"  Prediction: {bundle.target_name} = {p}" if bundle.task == "classification" else \
            f"  Prediction: {bundle.target_name} = {p:.4g}"
        if proba is not None:
            line += f"  (probability {proba.iloc[i].max():.0%})"
        if y_true is not None:
            t = y_true[i]
            line += (f"  | true: {t}  {'CORRECT' if t == p else 'WRONG'}" if bundle.task == "classification"
                     else f"  | true: {t:.4g}  (error {p - t:+.3g})")
        print(line + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", choices=list_datasets(), help="a registered dataset")
    src.add_argument("--csv", help="your own CSV file, or a folder with one CSV (e.g. my_data)")
    ap.add_argument("--target", help="target column of the CSV (default: the last column)")
    ap.add_argument("--task", choices=["classification", "regression"], help="task type of the CSV (default: guessed from the target)")
    ap.add_argument("--budget", type=int, default=20, help="number of trainings the agent may use")
    ap.add_argument("--seed", type=int, default=0, help="train/test split seed")
    ap.add_argument("--examples", type=int, default=3, help="held-out test rows to predict and show")
    ap.add_argument("--row", help="a new point with original column names: col=value,col2=value or JSON; "
                                  "missing columns are imputed")
    args = ap.parse_args()

    data = load_data(args)
    name = data.dataset_name
    print(f"=== Data: {name} ({data.task}), {len(data.X_train) + len(data.X_test)} rows, "
          f"{data.X_train.shape[1]} features")
    print(f"Split: train {len(data.X_train)} rows (the agent sees validation scores from 5-fold CV on these), "
          f"test {len(data.X_test)} rows (never shown to the agent)\n")

    settings = load_llm_settings()
    llm = make_backend(settings)
    model_name = settings.ollama.model if settings.backend == "ollama" else settings.transformers.model
    ctx = make_context(data, max_runs=args.budget)
    logger = PrintingLogger(f"demo_{name}_seed{args.seed}")
    print(f"=== The agent is working ({model_name}, budget {args.budget} trainings)")
    result = run_agent(ctx, llm, logger, LoopConfig())
    if not result.final or ctx.final_pipeline is None:
        print("The agent did not produce a working model.")
        return
    f = result.final
    logger.summary({"dataset": name, "seed": args.seed, "budget": args.budget, "llm": model_name, "demo": True,
                    "agent": asdict(result)})

    bundle = ModelBundle.from_task(ctx.final_pipeline, data, dataset=name, model=f["model"], params=f["params"],
                                   val_score=f["val_score"], test=f["test"], run_dir=str(logger.dir), llm=model_name)
    path = bundle.save(logger.dir / "model.joblib")
    print(f"\n=== The agent's choice: {f['model']} {f['params']}")
    print(f"Validation score (CV): {f['val_score']:.4f}  |  {result.steps} steps, {f['runs_used']} trainings, "
          f"models tried: {', '.join(result.models_tried)}")
    print(f"Model saved: {path}")

    rep = score_report(bundle, data)
    ref_best = None
    if args.dataset:
        ref_best = load_reference().best(args.dataset, split="test")
    print("\n=== Overall performance")
    for line in report_lines(rep, data.task, bundle.target_name, ref_best):
        print(line)

    X_test, y_test = original_test_table(data, bundle)
    if args.examples:
        print(f"\n=== Single predictions: {args.examples} test rows the agent never saw")
        show_predictions(bundle, X_test.head(args.examples), y_test[:args.examples])
    if args.row:
        row = parse_row(args.row)
        _, missing = bundle.to_model_input(row)
        print("=== New point (--row)")
        if missing:
            print(f"  Columns not given were filled with the train median / most frequent value: {', '.join(missing)}")
        show_predictions(bundle, row)
    print(f"Predict other data: python scripts/predict.py --model \"{path}\" --csv new.csv")


if __name__ == "__main__":
    main()
