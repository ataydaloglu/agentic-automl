# Agentic AutoML

An LLM agent (qwen3:4b-instruct via Ollama by default) that searches
scikit-learn / XGBoost models on small tabular datasets within a run budget.
It profiles the dataset, calls tools to train configs with cross-validation,
reads the feedback (train/val scores, time, errors), picks the next run, and
returns the best. It is compared with random search, Optuna and an exhaustive
small grid on the same budget, splits and seeds.

See the status note at the end.

## Layout

```
configs/                 YAML settings (global, LLM, datasets, experiment)
data/                    raw/, processed/, uploads/  (not committed)
results/                 runs/, cache/, figures/, tables/  (not committed)
notebooks/               exploration
scripts/                 CLI entry points (run_agent, run_baselines, run_experiment, make_report)
tests/                   unit tests
src/automl_agent/
  config.py              load settings
  data/                  registry, loader, profiler, splits
  preprocessing/         column_types, pipeline (impute, encode, scale)
  models/                catalog (allowed models), search_space (param ranges), factory
  evaluation/            metrics, cross_validation, final_test (held-out test, used once)
  runs/                  record, budget, history, cache
  tools/                 LLM tools: schemas, validation, profile_dataset, list_models,
                         train_model, get_history, finish, registry
  llm/                   ollama_client, prompts, tool_call_parser
  agent/                 state, feedback, loop, selection
  baselines/             base, random_search, optuna_search, grid_search
  experiments/           seeds, runner, storage
  analysis/              curves (best-so-far), summary, plots
  interfaces/            web_upload (later)
  utils/                 logging, timing
```

## Rules

- Tool inputs are strict JSON, validated against the model catalog and parameter
  ranges. Invalid input comes back to the agent as feedback, not an exception.
- Preprocessing is fixed and the same for every method.
- CV runs on the training split only. The held-out test set is scored once, at the end.
- Agent and baselines share the same budget, splits and seeds. Runs are cached.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # CUDA build
pip install -r requirements.txt
pytest -q tests
python scripts\llm_smoke_test.py          # downloads Qwen/Qwen2.5-0.5B-Instruct into models\huggingface on first run
python scripts\benchmark_datasets.py      # only to regenerate results\reference (datasets cache into data\raw)
```

The LLM backend is chosen in `configs/llm.yaml`: by default `backend: ollama` with
`qwen3:4b-instruct` (`ollama pull qwen3:4b-instruct`). Qwen2.5-0.5B-Instruct via
transformers is still available with `--backend transformers`.

## Demo: the agent picks a model, then it predicts new points

```
python scripts/demo.py --dataset concrete_strength --budget 10 --row "cement=350,water=170,age=28"
python scripts/demo.py --dataset phoneme --examples 4
python scripts/demo.py --csv my_data.csv --target price --task regression
```

The data is split into train and test. The agent only sees the anonymous train split through CV scores, and
each of its trainings is printed with its reason. Its final model is refit on the train split and saved as
`results/runs/<run>/model.joblib`. The bundle holds the fitted pipeline plus the harness-side mappings back to
the original column names, class labels and target units. The agent never sees these mappings. The demo then
reports the test score in plain terms: macro F1 and accuracy, or R² with MAE/RMSE in the target's own units.
It also predicts a few held-out test rows (prediction next to the true value) and an optional new point
(`--row`, with original column names; missing columns are imputed). Demo runs write no manifest, so they do
not appear in `results/experiments.csv`.

Predicting later with a saved model:

```
python scripts/predict.py --model results/runs/<run>/model.joblib --csv new.csv --out predictions.csv
python scripts/predict.py --model results/runs/<run>/model.joblib --row "cement=350,water=170,age=28"
python scripts/predict.py --model results/runs/<run>/model.joblib --info
```

## Experiment tracking

Every agent run writes `results/runs/<run>/manifest.json`: the LLM and its settings, the
budget, the system prompt (hash; full text in `results/prompts/<hash>.txt`), whether
overfit hints were on, the loop rules (defaults-first, reason field), scoring settings,
git commit (+ uncommitted-changes flag) and the results (chosen model, val/test scores
and points). `results/experiments.csv` has one row per run and is rebuilt from the
manifests; it is tracked in git, the run folders are not. Name an experiment with
`--tag`, e.g. `python scripts\run_agent.py --dataset sonar --tag no-hints`.
Runs made before manifests existed were labelled by `scripts\backfill_experiments.py`.

## Agent tools

`profile_dataset`, `list_models`, `train_model`, `get_history`, `get_budget`, `finish`
(schemas in `tools/schemas.py`, dispatch with `tools.dispatch(ctx, name, args)`).
The agent never sees which dataset it works on: columns are shuffled and renamed
f0..fN, the target is "target", classes are integers, a regression target is
standardized. `tests/test_no_leak.py` checks every tool output for the dataset name,
original column names and class labels. Invalid requests, training errors and cache
hits do not use budget. `finish` scores the chosen run once on the held-out test split.

## Running the agent

```
python scripts\run_agent.py --dataset sonar --budget 20
```
Prints the final run, its test score and its score against the reference; every
step is logged under `results\runs\`.

The first run of every model always uses its default params (the loop drops the
agent's params and tells it so), so a bad first guess cannot rule out a good model.
Scoring (`configs/scoring.yaml`): a score at or above the reference best gets 1.0
whatever the model; otherwise tiers by correct model and closeness.

Status (2026-12-15): the whole pipeline runs end to end. qwen3:4b-instruct scores
1.0 on sonar, phoneme, concrete and kin8nm at budget 20 (validation scores). It still
asks for configs it already tried (no budget cost, but wasted steps).
Not built yet: baselines (random search, Optuna), experiment runner and plots.
