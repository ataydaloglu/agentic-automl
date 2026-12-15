# Agentic AutoML

An LLM agent (qwen3:4b via Ollama, thinking off for tool calls) that searches
scikit-learn / XGBoost models on small tabular datasets within a run budget.
It profiles the dataset, calls tools to train configs with cross-validation,
reads the feedback (train/val scores, time, errors), picks the next run, and
returns the best. It is compared with random search, Optuna and an exhaustive
small grid on the same budget, splits and seeds.

Status: skeleton only. Every module has a docstring saying what it will do.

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

The LLM backend is chosen in `configs/llm.yaml` (`backend: transformers`, model
`Qwen/Qwen2.5-0.5B-Instruct`). The Ollama backend is kept but not used for now.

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

Status (2026-12-15): the whole pipeline runs end to end. With Qwen2.5-0.5B-Instruct
the agent is weak (few real trainings, repeated configs, mixed-up params).
Not built yet: baselines (random search, Optuna), experiment runner and plots.
