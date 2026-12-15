"""Load the agent scoring thresholds from configs/scoring.yaml."""
from dataclasses import dataclass
from pathlib import Path

import yaml

from automl_agent.config import PROJECT_ROOT

SCORING_CONFIG = PROJECT_ROOT / "configs" / "scoring.yaml"


@dataclass(frozen=True)
class ScoringConfig:
    correct_model_tolerance: float = 0.005
    top_score_tolerance: float = 0.01
    close_normalized: float = 0.9
    beat_best: float = 1.0
    correct_and_top: float = 1.0
    correct_but_lower: float = 0.75
    wrong_but_close: float = 0.5
    wrong_and_low_scale: float = 0.25


def load_scoring_config(path: Path = SCORING_CONFIG, split: str = "val") -> ScoringConfig:
    """split="test" applies the overrides in the file's `test:` block on top of the rest."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    test = raw.pop("test", None) or {}
    tiers = raw.pop("tiers", {})
    values = {**raw, **tiers}
    if split == "test":
        values.update({k: v for k, v in test.items() if k != "tiers"}, **(test.get("tiers") or {}))
    return ScoringConfig(**values)
