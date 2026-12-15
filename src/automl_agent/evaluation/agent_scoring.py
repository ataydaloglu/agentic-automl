"""Score the agent's final choice per dataset against the stored reference.

Tiers (thresholds in configs/scoring.yaml):
  1.0   any model whose score is >= the reference best (beat_best, Atay's rule)
  1.0   correct model and score >= best - top_score_tolerance
  0.75  correct model, lower score
  0.5   wrong model, normalized > close_normalized
  <=0.25 wrong model, lower score: wrong_and_low_scale * normalized, clipped at 0

"Correct model" = any model whose reference score is within correct_model_tolerance
of the dataset's best. Metrics are higher-is-better (macro F1, R2).

split="val": the agent's CV score of its chosen run vs the reference CV scores.
split="test": the agent's held-out test score vs the reference test scores (the same
unseen rows for both, so picking the best of many runs gives no advantage there).
Thresholds for test can be overridden in the `test:` block of scoring.yaml.
"""
from dataclasses import asdict, dataclass

import pandas as pd

from automl_agent.evaluation.scoring_config import ScoringConfig, load_scoring_config
from automl_agent.reference.lookup import Reference


@dataclass
class DatasetScore:
    dataset: str
    split: str              # val | test
    metric: str
    chosen_model: str
    agent_score: float
    best_model: str
    best_score: float
    worst_score: float
    correct_models: list[str]
    correct_model: bool
    gap_to_best: float      # agent - best (positive = beat the best default)
    normalized: float       # 1 = best default, 0 = worst default
    tier: str
    points: float


def correct_models(ref: Reference, dataset: str, tolerance: float, split: str = "val") -> list[str]:
    best = ref.best(dataset, split)[1]
    return [m for m in ref.models(dataset) if ref.score(dataset, m, split=split) >= best - tolerance]


def normalize(value: float, worst: float, best: float) -> float:
    return 1.0 if best == worst else (value - worst) / (best - worst)


def score_dataset(ref: Reference, dataset: str, chosen_model: str, agent_score: float,
                  cfg: ScoringConfig | None = None, split: str = "val") -> DatasetScore:
    cfg = cfg or load_scoring_config(split=split)
    best_model, best = ref.best(dataset, split)
    worst = ref.worst(dataset, split)[1]
    correct = correct_models(ref, dataset, cfg.correct_model_tolerance, split)
    is_correct = chosen_model in correct
    norm = normalize(agent_score, worst, best)

    if agent_score >= best:
        tier, points = "beat_best", cfg.beat_best
    elif is_correct and agent_score >= best - cfg.top_score_tolerance:
        tier, points = "correct_and_top", cfg.correct_and_top
    elif is_correct:
        tier, points = "correct_but_lower", cfg.correct_but_lower
    elif norm > cfg.close_normalized:
        tier, points = "wrong_but_close", cfg.wrong_but_close
    else:
        tier = "wrong_and_low"
        points = min(max(cfg.wrong_and_low_scale * norm, 0.0), cfg.wrong_and_low_scale)

    return DatasetScore(dataset, split, ref.primary_metric(dataset), chosen_model, agent_score, best_model, best,
                        worst, correct, is_correct, agent_score - best, norm, tier, points)


def score_val_and_test(ref: Reference, dataset: str, chosen_model: str, val_score: float,
                       test_score: float | None) -> dict[str, DatasetScore]:
    """Both scores for one final choice: {"val": ..., "test": ...} (test left out if unknown)."""
    out = {"val": score_dataset(ref, dataset, chosen_model, val_score, split="val")}
    if test_score is not None:
        out["test"] = score_dataset(ref, dataset, chosen_model, test_score, split="test")
    return out


def score_run(ref: Reference, results: dict[str, tuple[str, float]],
              cfg: ScoringConfig | None = None) -> pd.DataFrame:
    """results: {dataset: (chosen_model, agent_score)} -> one row per dataset."""
    cfg = cfg or load_scoring_config()
    rows = [asdict(score_dataset(ref, d, m, s, cfg)) for d, (m, s) in results.items()]
    return pd.DataFrame(rows)
