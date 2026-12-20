"""Write results/FINDINGS.md: the settings comparison table (from results/experiments.csv) and its reading.

The tables are regenerated from the CSV each time; the interpretation text below is
written by hand and should be updated when new experiments change the picture.
Usage: python scripts/make_findings.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from automl_agent.experiments.table import TABLE_PATH  # noqa: E402

RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "FINDINGS.md"

# (setting label, 0.5B tag, qwen3 tag)
SETTINGS = [
    ("Baseline (no rules)", "0.5b-baseline", "qwen3-baseline"),
    ("+ defaults first", "0.5b-defaults-first", "qwen3-defaults-first"),
    ("+ reason + overfit hints", "0.5b-reason-hints", "qwen3-reason-hints"),
    ("+ reason, no hints", "0.5b-no-hints", "qwen3-no-hints"),
]

LOOP_VALUE = [
    ("Agent, feedback (reason + hints)", "qwen3-reason-hints"),
    ("Agent, feedback (no hints)", "qwen3-no-hints"),
    ("Agent, no feedback (never sees scores)", "qwen3-no-feedback"),
    ("Random search (mean of 5 seeds)", "random-search"),
]

LOOP_READING = """### Reading

- **The no-feedback agent did as well as the feedback agent.** The reason is the defaults-first rule: in its
  first 7 runs the agent tries every model with default settings, and the reference consists of exactly these 7
  default runs. So even without feedback the reference best is always tried, and the final "pick the best by
  val" step finds it. In this setup and on these 4 datasets the contribution of feedback cannot be measured.
- **Random search is worse,** especially on test. With some seeds it never tries the good model (e.g. SVM on
  Kin8nm) or tries it with very poor settings.
- **What this means:** the current scoring ("did it reach the reference best?") saturates easily with the
  defaults-first rule. Measuring the value of feedback needs a harder target. Options: a smaller budget (e.g.
  5-8, so that not all 7 models can be tried), how far it gets beyond the defaults (normalized score), or a
  reference built from tuned best scores instead of defaults.
"""

BUDGET_READING = """### Reading

- **At low budgets feedback made no clear difference either.** Both agents spend the whole budget on trying
  different models with default settings first. At budget 5 they try 5 different models and never get to
  tuning. At budget 8 they try all 7 models and tune once. Which models to try is decided up front by both,
  from the data profile; the results do not change this decision.
- **At budget 5 neither agent tried SVM on Kin8nm** and both scored low there (0.18). The feedback agent is
  slightly ahead on test normalized score (0.89 vs 0.68), but this is a single-seed difference over 4 runs,
  caused mainly by a different model chosen on Sonar, whose test split is very noisy.
- **Random search is worse than both agents at every budget.** The agent's value currently comes from knowing
  which models to try and in which order, i.e. from its up-front choice based on the data profile, not from
  deciding based on the results.
- **Measuring the value of feedback** needs a setup where the agent really has to choose between exploring and
  tuning, e.g. budget 10-12: after the 7 default runs the remaining runs are used for tuning, where feedback
  can help. A reliable measurement also needs more seeds and all 10 datasets.
"""

READING = """## Reading

- **The 0.5B model does not work as an agent.** After 1-3 trainings it produces broken replies instead of a tool
  call, such as "(train_model, {})" or echoing the results table. The loop therefore stops and it stays on the
  first model it tried, ExtraTrees. That is why changing the settings changed nothing for 0.5B. Its scores come
  from luck, because ExtraTrees is already the best model on some datasets.
- **qwen3:4b-instruct really behaves like an agent:** it performs 16-20 trainings with almost no broken replies.
- **The largest effect comes from the defaults-first rule.** Without it the agent tried models with poor settings
  and discarded the right model. Val points rose from 0.47 to 1.0.
- **The reason field and overfit hints** raised test points a little (from 0.66 to 0.80).
- **Removing the hints** made almost no difference on test (0.78), but the share of "simplify" in the agent's
  reasons fell from 88% to 30%.
- **Capacity threshold:** for the agentic loop to work, the LLM must be above a certain capacity. 0.5B is below
  this threshold, 4B above it.

## Caveats

- Each setting was measured with one seed (0) on 4 datasets: Sonar, Phoneme, Concrete, Kin8nm. Budget 20.
  More seeds are needed for the differences to be conclusive.
- Sonar's test split has 42 rows, so its test score is very noisy.
- All points are computed with the current rules: a result that beats the best gets 1.0, others are tiered.
- Runs marked invalid (`valid = False`) are left out of the tables.
"""


def _trainings(run: str) -> int:
    steps = RUNS / run / "steps.jsonl"
    if not steps.exists():
        return 0
    return sum(1 for line in steps.read_text(encoding="utf-8").splitlines()
               if (json.loads(line).get("result") or {}).get("budget_used"))


def _fmt(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:.2f}"


BUDGET_METHODS = [("Agent, feedback", "qwen3-no-hints"), ("Agent, no feedback", "qwen3-no-feedback"),
                  ("Random search (5 seeds)", "random-search")]


def budget_section(d: pd.DataFrame) -> list[str]:
    d = d[d["tag"].isin([t for _, t in BUDGET_METHODS])]
    if d.empty:
        return []
    g = d.groupby(["budget", "tag"]).agg(val=("val_points", "mean"), test=("test_points", "mean"),
                                         vn=("val_normalized", "mean"), tn=("test_normalized", "mean"),
                                         models=("n_models_tried", "mean"), tried=("tried_ref_best", "mean"),
                                         chose=("chose_correct_model", "mean"), n=("run", "count"))
    lines = ["", "## Budget × method", "",
             "qwen3:4b-instruct, 4 datasets. \"Models\" = number of different models tried (out of 7). \"Tried best\" = "
             "share of runs that tried the reference's best model at least once. \"Chose correct\" = share of runs "
             "whose chosen model is in the list of correct models.", "",
             "| Budget | Method | Val points | Test points | Val normalized | Test normalized | Models | Tried best "
             "| Chose correct | Runs |", "|---|---|---|---|---|---|---|---|---|---|"]
    for budget in sorted(d["budget"].unique()):
        for label, tag in BUDGET_METHODS:
            if (budget, tag) in g.index:
                r = g.loc[(budget, tag)]
                lines.append(f"| {budget} | {label} | {_fmt(r.val)} | {_fmt(r.test)} | {_fmt(r.vn)} | {_fmt(r.tn)} "
                             f"| {r.models:.1f} | {r.tried:.0%} | {r.chose:.0%} | {int(r.n)} |")
    return lines + ["", BUDGET_READING]


def _after_defaults(run: str) -> dict:
    """What a run did with the runs left after each model had its first (default) run.

    Returns tuning runs (a model already tried), new-model runs, and the best val before/after."""
    steps = RUNS / run / "steps.jsonl"
    seen, best_before, best_after, tune, new = set(), None, None, 0, 0
    for line in steps.read_text(encoding="utf-8").splitlines():
        r = json.loads(line).get("result") or {}
        if not r.get("budget_used"):
            continue
        all_tried = len(seen) == 7
        if all_tried:
            tune += r["model"] in seen
            best_after = max(best_after or -1e9, r["val_score"])
        else:
            new += r["model"] not in seen
            best_before = max(best_before or -1e9, r["val_score"])
        seen.add(r["model"])
    return {"tune": tune, "best_before": best_before, "best_after": best_after,
            "improved": best_after is not None and best_before is not None and best_after > best_before}


def feedback_section(d: pd.DataFrame) -> list[str]:
    """Budget 10: feedback vs no-feedback agent, paired by dataset and LLM seed, uncapped scores."""
    d = d[(d["budget"] == 10) & d["tag"].isin(["qwen3-no-hints", "qwen3-no-feedback"])].copy()
    if d.empty:
        return []
    d["method"] = d["tag"].map({"qwen3-no-hints": "fb", "qwen3-no-feedback": "nofb"})
    extra = d["run"].map(_after_defaults)
    d["tune"] = extra.map(lambda x: x["tune"])
    d["improved"] = extra.map(lambda x: x["improved"])
    p = d.pivot_table(index=["dataset", "llm_seed"], columns="method",
                      values=["val_score", "test_score", "val_normalized", "test_normalized"])
    p = p.dropna()
    diff = pd.DataFrame({k: p[(k, "fb")] - p[(k, "nofb")] for k in
                         ("val_score", "test_score", "val_normalized", "test_normalized")})
    lines = ["", "## Budget 10: does feedback make even a small difference?", "",
             "qwen3:4b-instruct, budget 10, defaults-first on, temperature 0.7, 3 LLM seeds (0, 1, 2); both agents "
             "with the same settings. Raw scores and the normalized score are used so that the points do not cap. "
             "Difference = feedback − no feedback, paired by dataset and seed.", "",
             "| Dataset | Val (fb / no fb) | Test (fb / no fb) | Val diff. mean ± sd | Test diff. mean ± sd "
             "| Pairs |", "|---|---|---|---|---|---|"]
    for ds in sorted(p.index.get_level_values(0).unique()):
        q, f = p.loc[ds], diff.loc[ds]
        lines.append(f"| {ds} | {q[('val_score', 'fb')].mean():.4f} / {q[('val_score', 'nofb')].mean():.4f} "
                     f"| {q[('test_score', 'fb')].mean():.4f} / {q[('test_score', 'nofb')].mean():.4f} "
                     f"| {f['val_score'].mean():+.4f} ± {f['val_score'].std(ddof=0):.4f} "
                     f"| {f['test_score'].mean():+.4f} ± {f['test_score'].std(ddof=0):.4f} | {len(f)} |")
    lines += ["", f"All pairs ({len(diff)}): val normalized difference {diff['val_normalized'].mean():+.3f} "
              f"(fb ahead: {(diff['val_score'] > 0).sum()}, tied: {(diff['val_score'] == 0).sum()}, "
              f"no fb ahead: {(diff['val_score'] < 0).sum()}); test normalized difference {diff['test_normalized'].mean():+.3f} "
              f"(fb ahead: {(diff['test_score'] > 0).sum()}, tied: {(diff['test_score'] == 0).sum()}, "
              f"no fb ahead: {(diff['test_score'] < 0).sum()}).", "",
              "The runs left after the 7 default runs:", "",
              "| Method | Tuning runs (per run, out of 3) | Runs that improved the best val |", "|---|---|---|"]
    for m, label in (("fb", "Feedback"), ("nofb", "No feedback")):
        x = d[d["method"] == m]
        lines.append(f"| {label} | {x['tune'].mean():.1f} | {int(x['improved'].sum())} / {len(x)} |")
    return lines + ["", FEEDBACK_READING]


MAIN_CONCLUSIONS = """## Main conclusions

- **Full experiment on 10 datasets (the most reliable result, below):** at budget 10 the agent loop reaches the
  reference best on all 10 datasets and clearly beats random search (test normalized 0.95–0.98 vs 0.86). At
  budgets 3–5, however, the agent, random search and the "one run" zero-shot (always xgboost) are close; the
  large low-budget gap seen on 4 datasets did not generalize. Feedback again made no difference; at budget 20
  the feedback agent got stuck repeating and could not use all its runs.

The first points below come from the 4-dataset development experiments:

- **The loop is most valuable at low budgets.** With 3 runs the agent loop clearly beats random search on test
  (normalized 0.93 vs 0.70). It also beats zero-shot: one answer with the same prompt scores 0.12, with the
  "you have one run" prompt 0.66.
- **As the budget grows the methods converge,** because finding a good result on these datasets becomes easy.
  But random search stays behind by a gap that does not close even at 20 runs: test points agent 0.78-0.80,
  random 0.64 (normalized 0.88-0.96 vs 0.75).
- **What saturates is feedback.** Once the budget covers the defaults of all 7 models (8 and above), the agent
  that sees the results and the agent that plans without seeing them end up in the same place, because tuning
  beyond the defaults gains at most 0.014 (figure 7).
- **Model size matters:** the 0.5B model cannot work as an agent (broken replies after 1-3 trainings), 4B can.
- **The defaults-first rule is the most effective single setting;** in the hard-setting pilot, with the rule off,
  feedback could not make up for it.
"""


SMALL = [("small-agent", "Agent (same prompt)"), ("one-shot", "Agent, \"you have one run\" prompt (fair zero-shot)"),
         ("small-random", "Random search")]


def small_section(d: pd.DataFrame) -> list[str]:
    """Zero-shot (budget 1) vs agentic loop (budget 3, 5) vs random search, same default prompt."""
    d = d[d["tag"].isin([t for t, _ in SMALL])].copy()
    if d.empty:
        return []
    g = d.groupby(["budget", "tag"]).agg(val=("val_points", "mean"), test=("test_points", "mean"),
                                         vn=("val_normalized", "mean"), tn=("test_normalized", "mean"),
                                         tried=("tried_ref_best", "mean"), chose=("chose_correct_model", "mean"),
                                         n=("run", "count"))
    lines = ["", "## Zero-shot, agent loop and random search (budgets 1, 3, 5)", "",
             "The same default system prompt. Budget 1 = zero-shot: the agent gives a single answer (with the "
             "defaults-first rule on, this is in effect a model choice), and that model is trained and tested. "
             "Budgets 3 and 5 = the loop: it sees the results and chooses the next run. Agent: temperature 0.7, "
             "3 LLM seeds; random search: 5 seeds. 4 datasets.", "",
             "| Budget | Method | Val points | Test points | Val normalized | Test normalized | Tried best model "
             "| Chose correct | Runs |", "|---|---|---|---|---|---|---|---|---|"]
    for budget in sorted(d["budget"].unique()):
        for tag, label in SMALL:
            if (budget, tag) in g.index:
                r = g.loc[(budget, tag)]
                name = label + (" = zero-shot" if budget == 1 and tag == "small-agent" else "")
                lines.append(f"| {budget} | {name} | {_fmt(r.val)} | {_fmt(r.test)} | {_fmt(r.vn)} | {_fmt(r.tn)} "
                             f"| {r.tried:.0%} | {r.chose:.0%} | {int(r.n)} |")
    a = d[d["tag"] == "small-agent"]
    per = a.pivot_table(index="dataset", columns="budget", values="test_normalized", aggfunc="mean")
    lines += ["", "The agent's test normalized score per dataset:", "",
              "| Dataset | " + " | ".join(f"Budget {b}" for b in per.columns) + " |", "|---" * (len(per.columns) + 1) + "|"]
    for ds, row in per.iterrows():
        lines.append(f"| {ds} | " + " | ".join(_fmt(v) for v in row) + " |")
    first = a[a["budget"] == 1].groupby("dataset")["chosen_model"].agg(lambda x: ", ".join(sorted(set(x))))
    lines += ["", "Zero-shot answers (model chosen at budget 1): "
              + "; ".join(f"{ds}: {m}" for ds, m in first.items()) + "."]
    return lines + ["", SMALL_READING]


SMALL_READING = """### Reading

- **Zero-shot with the same prompt is very poor (test normalized 0.12).** In its single answer the agent always
  chose the simplest model (ridge for regression, logistic_regression for classification), in all 12 runs. The
  reason is the prompt: it says "first try several different models", so the agent treats the first step as a
  starting point, not as its best guess. This is the result of using the same prompt without the loop; a
  separate "you have one run, choose the best model" prompt can do better.
- **Fair zero-shot (a separate prompt saying "you have one run, choose the best model", `--one-shot`):** the
  agent chose xgboost in all 12 runs. Test normalized 0.66 (val 0.87): much better than zero-shot with the same
  prompt (0.12) and random search with one run (0.53), but behind the 3-run loop (0.93). xgboost is a "usually
  the best" guess; it fails on Kin8nm (SVM is best) and Sonar. The loop corrects this general guess for the data.
- **The loop makes a large difference even with 3 runs:** test normalized 0.12 → 0.93. It sees the results and
  moves on to stronger models (xgboost, random_forest, extra_trees).
- **The agent loop is clearly better than random search on test** (0.89-0.93 vs 0.70 at budgets 3 and 5). At
  budget 1 random search beats the agent, because the agent always picks the weakest model.
- **The drop in test points from budget 3 to 5** (0.80 → 0.60) comes mostly from Sonar's small test split; the
  normalized scores (0.93 and 0.89) are close. On Kin8nm the best model (SVM) was not tried at either budget.
"""


HARD = [("hard-feedback", "Agent, feedback"), ("hard-no-feedback", "Agent, no feedback"),
        ("hard-random", "Random search")]


def _mean_try(run: str) -> float:
    """Mean val score of the run's trainings: how good the chosen configs were on average."""
    vals = [r["val_score"] for line in (RUNS / run / "steps.jsonl").read_text(encoding="utf-8").splitlines()
            if (r := json.loads(line).get("result") or {}).get("budget_used")]
    return sum(vals) / len(vals) if vals else float("nan")


def hard_section(d: pd.DataFrame) -> list[str]:
    """Pilot: wide search space, defaults-first off, budget 10. Feedback vs no-feedback (paired) and random."""
    d = d[d["tag"].isin([t for t, _ in HARD])].copy()
    if d.empty:
        return []
    d["mean_try"] = d["run"].map(_mean_try)
    lines = ["", "## Hard-setting pilot: wide parameter ranges, defaults-first off", "",
             "qwen3:4b-instruct, budget 10, extreme/poor values added to the parameter choices (`--search-space wide`), "
             "the agent chooses the settings itself from the first run on. Agents: temperature 0.7, 2 LLM seeds; "
             "random search: the same wide catalog, 5 seeds. Raw scores (uncapped).", "",
             "| Dataset | Method | Val | Test | Mean val per run | Models tried | Runs |", "|---|---|---|---|---|---|---|"]
    g = d.groupby(["dataset", "tag"]).agg(val=("val_score", "mean"), test=("test_score", "mean"),
                                          tr=("mean_try", "mean"), m=("n_models_tried", "mean"), n=("run", "count"))
    for ds in sorted(d["dataset"].unique()):
        for tag, label in HARD:
            if (ds, tag) in g.index:
                r = g.loc[(ds, tag)]
                lines.append(f"| {ds} | {label} | {r.val:.4f} | {r.test:.4f} | {r.tr:.4f} | {r.m:.1f} | {int(r.n)} |")
    a = d[d["tag"].isin(["hard-feedback", "hard-no-feedback"])]
    p = a.pivot_table(index=["dataset", "llm_seed"], columns="tag",
                      values=["val_score", "test_score", "val_normalized", "test_normalized", "mean_try"]).dropna()
    if len(p):
        diff = pd.DataFrame({k: p[(k, "hard-feedback")] - p[(k, "hard-no-feedback")]
                             for k in ("val_score", "test_score", "val_normalized", "test_normalized", "mean_try")})
        lines += ["", f"Paired difference, feedback − no feedback ({len(diff)} pairs): "
                  f"val {diff['val_score'].mean():+.4f} (fb ahead {(diff['val_score'] > 0).sum()}, "
                  f"tied {(diff['val_score'] == 0).sum()}, no fb ahead {(diff['val_score'] < 0).sum()}); "
                  f"test {diff['test_score'].mean():+.4f} (fb ahead {(diff['test_score'] > 0).sum()}, "
                  f"tied {(diff['test_score'] == 0).sum()}, no fb ahead {(diff['test_score'] < 0).sum()}); "
                  f"mean val per run {diff['mean_try'].mean():+.4f}."]
    gm = d.groupby("tag")[["val_normalized", "test_normalized"]].mean()
    lines += ["", "Mean normalized score (1 = the reference's best default): "
              + "; ".join(f"{label} val {gm.loc[t, 'val_normalized']:.3f} / test {gm.loc[t, 'test_normalized']:.3f}"
                          for t, label in HARD if t in gm.index) + "."]
    return lines + ["", HARD_READING]


HARD_READING = """### Reading

- **Feedback gave no advantage in the hard setting either.** In 4 of 8 pairs the feedback agent and in 4 the
  no-feedback agent is ahead on val; the mean difference is close to zero (val −0.004, test −0.002).
- **The feedback agent's individual choices are a little better** (mean val per run +0.028), so it does read the
  results and move away from poor settings. But the best result, which is what gets chosen, stays at the same
  level for both.
- **Feedback can also teach the wrong lesson.** On Kin8nm the feedback agent tried SVM with a poor setting
  (gamma 0.001), got 0.43 and never returned to SVM, although SVM with default settings scores 0.845 and is the
  best model. Both agents stayed at 0.70. It reads a single bad run as "this model is bad".
- **The feedback agent sometimes gets stuck repeating:** in 4 of 8 runs it asked for the same settings again and
  1-2 runs were lost (stuck_repeating / max_steps). The no-feedback agent always used all 10 runs.
- **The defaults-first rule is worth more than feedback.** With the rule on, both agents reached the reference
  (normalized ≈ 1.0); with the rule off and wide ranges both stayed at 0.88-0.92. Random search matches the
  feedback agent on val (0.884) and is behind on test (0.709).
- **Conclusion:** the 4B model reads the results and reacts, but these reactions do not improve the best result.
  Its value comes less from learning from results than from knowing good starting settings and which models to
  try. The pilot is small (4 datasets, 2 seeds); a longer run would make this result more solid.
"""


FEEDBACK_READING = """### Reading

- **Feedback has no measurable effect.** In 4 of 12 pairs the feedback agent is ahead, in 5 the no-feedback
  agent, and 3 are tied. The differences are small and their direction changes from dataset to dataset.
- **The only notable difference is on Sonar** (val +0.014 in favour of feedback, test −0.048 against it).
  Sonar's test split has 42 rows, so a single sample is worth ~0.024. This difference is at the noise level.
- **Both agents spent the 3 runs left after the 7 defaults on tuning,** and both improved the best val in 6 of
  12 runs. The no-feedback agent can improve too because of the final "pick the best by val" step: even blind
  tuning works when the good result is picked automatically.
- **The spread across seeds is very small** (runs are nearly identical even at temperature 0.7). So mean ± sd
  shows the model's stability more than noise; more seeds would very likely not change the result.
- **Conclusion:** in this setup (qwen3:4b, this catalog, these 4 datasets) seeing the results does not improve
  the agent's decisions in a meaningful way. The agent's value comes from knowing which models to try from the
  data profile.
"""


FULL = [("full-one-shot", "Agent, one-run prompt (zero-shot)"), ("full-agent", "Agent, feedback"),
        ("full-no-feedback", "Agent, no feedback"), ("full-random", "Random search")]


def _rep(d: pd.DataFrame) -> pd.Series:
    """Repetition id: the random-search seed from the run name, else the LLM seed."""
    return d["run"].str.extract(r"_random(\d+)")[0].astype(float).fillna(d["llm_seed"]).fillna(0).astype(int)


def full_section(d: pd.DataFrame) -> list[str]:
    """The full experiment: all 10 datasets, budgets 1-20, agents x3 LLM seeds, random search x5 seeds."""
    d = d[d["tag"].isin([t for t, _ in FULL])].copy()
    if d.empty:
        return []
    d["rep"] = _rep(d)
    n_ds = d["dataset"].nunique()
    lines = ["", f"## Full experiment: {n_ds} datasets", "",
             "Default settings (defaults-first on, reason field, no hints), qwen3:4b-instruct, temperature 0.7. "
             "Agents 3 LLM seeds, random search 5 seeds. At budget 1 the feedback agent = zero-shot with the same "
             "prompt. Normalized score: 1 = the reference's best default model. ± = standard deviation across seeds "
             "(the datasets are averaged per seed first).", "",
             "| Budget | Method | Val points | Test points | Val normalized | Test normalized | Test normalized median "
             "| Tried best | Chose correct | Runs |", "|---|---|---|---|---|---|---|---|---|---|"]
    for budget in sorted(d["budget"].unique()):
        for tag, label in FULL:
            x = d[(d["tag"] == tag) & (d["budget"] == budget)]
            if x.empty:
                continue
            per_rep = x.groupby("rep")[["val_normalized", "test_normalized"]].mean()
            sd = lambda c: f" ± {per_rep[c].std():.2f}" if len(per_rep) > 1 else ""
            lines.append(f"| {budget} | {label} | {_fmt(x.val_points.mean())} | {_fmt(x.test_points.mean())} "
                         f"| {_fmt(x.val_normalized.mean())}{sd('val_normalized')} "
                         f"| {_fmt(x.test_normalized.mean())}{sd('test_normalized')} "
                         f"| {_fmt(x.test_normalized.median())} | {x.tried_ref_best.mean():.0%} "
                         f"| {x.chose_correct_model.mean():.0%} | {len(x)} |")
    # paired feedback vs no feedback
    for budget in (10, 20):
        a = d[(d["tag"] == "full-agent") & (d["budget"] == budget)].set_index(["dataset", "llm_seed"])
        b = d[(d["tag"] == "full-no-feedback") & (d["budget"] == budget)].set_index(["dataset", "llm_seed"])
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        parts = []
        for split in ("val", "test"):
            diff = a.loc[common, f"{split}_score"] - b.loc[common, f"{split}_score"]
            parts.append(f"{split} {diff.mean():+.4f} (fb ahead {(diff > 1e-9).sum()}, tied {(diff.abs() <= 1e-9).sum()}, "
                         f"no fb ahead {(diff < -1e-9).sum()})")
        lines += ["", f"Budget {budget}, paired difference feedback − no feedback ({len(common)} pairs, raw scores): "
                  + "; ".join(parts) + "."]
    # per dataset at the largest budget present for the agents
    top = int(d[d["tag"] == "full-agent"]["budget"].max())
    per = d[d["budget"] == top].pivot_table(index="dataset", columns="tag", values="test_normalized", aggfunc="mean")
    cols = [(t, l) for t, l in FULL if t in per.columns]
    lines += ["", f"Test normalized score per dataset, budget {top}:", "",
              "| Dataset | " + " | ".join(l for _, l in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for ds, row in per.iterrows():
        lines.append(f"| {ds} | " + " | ".join(_fmt(row[t]) for t, _ in cols) + " |")
    one = d[d["tag"] == "full-one-shot"].groupby("dataset")["chosen_model"].agg(lambda x: ", ".join(sorted(set(x))))
    zero = d[(d["tag"] == "full-agent") & (d["budget"] == 1)].groupby("dataset")["chosen_model"].agg(
        lambda x: ", ".join(sorted(set(x))))
    lines += ["", "Zero-shot choices, one-run prompt: " + "; ".join(f"{k}: {v}" for k, v in one.items()) + ".",
              "", "Zero-shot choices, same prompt (budget 1): " + "; ".join(f"{k}: {v}" for k, v in zero.items()) + "."]
    return lines + ["", FULL_READING]


FULL_READING = """### Reading

- **On 10 datasets the low-budget picture is less clear than on 4.** At budgets 3 and 5 the agent loop and
  random search are almost equal on val (normalized 0.91–0.95 vs 0.93–0.94). Per dataset at budget 3 the agent
  is ahead on 4 datasets and random search on 6. The test gap (0.94 vs 0.86) comes largely from Sonar, whose
  test split has 42 rows and where random search scores very low. Without Sonar, at budget 3 the agent scores
  0.938 and random search 0.935.
- **The one-run prompt is a strong start.** In a single answer the agent picks xgboost on all 10 datasets: val
  0.94, test 0.85 (0.95 without Sonar). On these datasets the xgboost default is usually very close to the best.
  A single answer with the same prompt is again very poor (0.05), because the agent always picks the simplest
  model as its first step.
- **The agent's clear advantage shows at budget 10.** Because it tries all 7 models with defaults, in all 30 runs
  it finds the reference's best model and chooses a correct model. Random search tries it in 80% of the runs and
  chooses correctly in 70%. Val normalized 1.02 vs 0.96, test 0.95–0.98 vs 0.86. The largest gap is on Kin8nm
  (SVM; agent 1.00, random search 0.66).
- **At budget 20 random search catches up** (val 1.00, test 0.90; 0.99 without Sonar). The agents score
  1.02 / 0.96–1.01.
- **Feedback again made no difference.** At budget 10, 18 of 30 pairs are tied with 6 wins each. At budget 20 the
  no-feedback agent is slightly ahead: 15 vs 6 on val, test normalized 1.01 vs 0.96. The reason is a behaviour
  problem: at budget 20 the feedback agent asked for the same settings over and over in 22 of 30 runs and the
  loop was stopped (stuck_repeating). On average it used only 14.7 of its 20 runs. The no-feedback agent always
  used all 20.
- **Conclusion:** on 10 datasets the value of the agent loop is "trying the 7 models systematically and reliably
  finding the best". Once the budget allows this (8–10), it is reliably better than both random search and a
  single answer. At very low budgets (3–5) a strong default guess (xgboost) and random search come close to the
  agent. The 4-dataset result "a large gap even with 3 runs" did not generalize to 10 datasets.
"""


FIGURES = [
    ("1_llm_size.png", "LLM size: 0.5B and 4B, val/test points per setting"),
    ("2_prompt_ablation.png", "qwen3:4b settings ablation"),
    ("3_budget_method.png", "Budget × method (normalized score)"),
    ("4_budget10_paired_diff.png", "Budget 10: feedback − no feedback, paired difference per dataset"),
    ("5_best_score_curve.png", "Best val score so far after each run (budget 20)"),
    ("6_behaviour.png", "Behaviour: number of trainings and broken replies"),
    ("7_tuning_gain.png", "Budget 10: gain of the tuning runs after the defaults"),
    ("9_zero_shot_loop.png", "Zero-shot (budget 1), agent loop (3, 5) and random search"),
    ("8_hard_setting.png", "Hard-setting pilot: wide parameter ranges, defaults-first off, budget 10"),
    ("10_full_budget.png", "Full experiment, 10 datasets: zero-shot, agent loop and random search by budget"),
    ("11_full_datasets_b10.png", "Full experiment, budget 10: test normalized score per dataset"),
]


def main() -> None:
    d = pd.read_csv(TABLE_PATH)
    d = d[d["valid"]].copy()
    d["trainings"] = d["run"].map(_trainings)
    d_all = d
    d = d[(d["budget"] == 20) & (d["search_space"] == "default")]  # settings/loop sections: budget-20 runs
    g = d.groupby("tag").agg(prompt=("system_prompt", "first"), n=("run", "count"), val=("val_points", "mean"),
                             test=("test_points", "mean"), trainings=("trainings", "mean"),
                             invalid=("invalid_replies", "mean"))

    def cell(tag: str, *cols: str) -> str:
        return " / ".join(_fmt(g.loc[tag, c]) for c in cols) if tag in g.index else "–"

    lines = ["# Findings: how do the val and test scores change with the settings?", "",
             "This file is generated by `scripts/make_findings.py` from the `results/experiments.csv` table.",
             "Unless stated otherwise, points are the mean over 4 datasets, 1.0 is best.", "", MAIN_CONCLUSIONS, "",
             "## Points (val / test)", "",
             "| Setting | Prompt | 0.5B | qwen3:4b-instruct |", "|---|---|---|---|"]
    for label, small, big in SETTINGS:
        prompt = g.loc[big, "prompt"] if big in g.index else "–"
        lines.append(f"| {label} | {prompt} | {cell(small, 'val', 'test')} | {cell(big, 'val', 'test')} |")
    lines += ["", "## Behaviour per run (trainings / broken replies)", "",
              "| Setting | 0.5B | qwen3:4b-instruct |", "|---|---|---|"]
    for label, small, big in SETTINGS:
        lines.append(f"| {label} | {cell(small, 'trainings', 'invalid')} | {cell(big, 'trainings', 'invalid')} |")
    lines += ["", "## Test points per dataset", ""]
    per = d.pivot_table(index="tag", columns="dataset", values="test_points", aggfunc="mean")
    order = [t for pair in SETTINGS for t in pair[1:] if t in per.index]
    per = per.loc[order]
    lines += ["| Experiment | " + " | ".join(per.columns) + " |", "|---" * (len(per.columns) + 1) + "|"]
    for tag, row in per.iterrows():
        lines.append(f"| {tag} | " + " | ".join(_fmt(v) for v in row) + " |")
    lines += ["", "## Does the loop work? Feedback agent, no-feedback agent, random search", "",
              "qwen3:4b-instruct, budget 20, the same 4 datasets. Normalized score: 1 = the reference best, "
              "0 = the reference worst; above 1 means beating the reference.", "",
              "| Method | Val points | Test points | Val normalized | Test normalized | Runs |", "|---|---|---|---|---|---|"]
    h = d.groupby("tag").agg(val=("val_points", "mean"), test=("test_points", "mean"),
                             vn=("val_normalized", "mean"), tn=("test_normalized", "mean"), n=("run", "count"))
    for label, tag in LOOP_VALUE:
        if tag in h.index:
            r = h.loc[tag]
            lines.append(f"| {label} | {_fmt(r.val)} | {_fmt(r.test)} | {_fmt(r.vn)} | {_fmt(r.tn)} | {int(r.n)} |")
    lines += ["", LOOP_READING]
    lines += budget_section(d_all)
    lines += feedback_section(d_all)
    lines += hard_section(d_all)
    lines += small_section(d_all)
    lines += full_section(d_all)
    lines += ["", "## Figures", "", "Regenerated with `python scripts/make_figures.py`.", ""]
    for f, cap in FIGURES:
        if (ROOT / "results" / "figures" / f).exists():
            lines += [f"**{cap}**", "", f"![{cap}](figures/{f})", ""]
    lines += ["", READING]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
