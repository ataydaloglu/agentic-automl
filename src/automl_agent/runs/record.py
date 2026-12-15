"""Data class for one training run: config, scores, time, error, run index."""
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RunRecord:
    run_id: int
    model: str
    params: dict[str, Any]
    val_score: float | None = None        # primary metric, CV mean on the training split
    val_std: float | None = None
    train_score: float | None = None
    extra: dict[str, float] = field(default_factory=dict)  # secondary metric(s), val mean
    fit_time_s: float = 0.0
    cached: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.val_score is not None

    @property
    def overfit_gap(self) -> float | None:
        return None if not self.ok else self.train_score - self.val_score

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["overfit_gap"] = self.overfit_gap
        return d
