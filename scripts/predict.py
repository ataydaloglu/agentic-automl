"""Predict with a model saved by scripts/demo.py (model.joblib).

  python scripts/predict.py --model results/runs/<run>/model.joblib --csv new.csv [--out predictions.csv]
  python scripts/predict.py --model results/runs/<run>/model.joblib --row "col=1.5,other=a"
  python scripts/predict.py --model results/runs/<run>/model.joblib --info

Input uses the original column names; output is in original class labels or target units.
Missing columns are imputed (train median / most frequent value); extra columns are ignored.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from automl_agent.serving import load_bundle, parse_row  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to model.joblib")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="CSV with the feature columns (a target column, if present, is ignored)")
    src.add_argument("--row", help="one point: col=value,col2=value or JSON")
    src.add_argument("--info", action="store_true", help="show what the model expects and how it scored")
    ap.add_argument("--out", help="write the CSV with a prediction column here")
    args = ap.parse_args()

    b = load_bundle(Path(args.model))
    if args.info:
        print(json.dumps({"task": b.task, "target": b.target_name, "columns": b.feature_names,
                          "classes": b.class_names, **{k: v for k, v in b.info.items()}}, indent=2, default=str))
        return
    X = pd.read_csv(args.csv) if args.csv else parse_row(args.row)
    _, missing = b.to_model_input(X)
    if missing:
        print(f"Imputed (not given): {', '.join(missing)}", file=sys.stderr)
    out = X.copy()
    out[f"predicted_{b.target_name}"] = b.predict(X)
    proba = b.predict_proba(X)
    if proba is not None:
        out["probability"] = proba.max(axis=1).round(3)
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"wrote {args.out} ({len(out)} rows)")
    else:
        print(out.tail(20).to_string(index=False) if len(out) > 1 else out.T.to_string(header=False))


if __name__ == "__main__":
    main()
