"""Ordered list of runs with best-so-far lookup and a compact summary for the prompt."""
from typing import Any

from automl_agent.runs.record import RunRecord


class History:
    def __init__(self):
        self.runs: list[RunRecord] = []

    def next_id(self) -> int:
        return len(self.runs) + 1

    def add(self, run: RunRecord) -> RunRecord:
        self.runs.append(run)
        return run

    def get(self, run_id: int) -> RunRecord | None:
        return next((r for r in self.runs if r.run_id == run_id), None)

    def successful(self) -> list[RunRecord]:
        return [r for r in self.runs if r.ok]

    def best(self) -> RunRecord | None:
        ok = self.successful()
        return max(ok, key=lambda r: (r.val_score, -(r.val_std or 0))) if ok else None

    def best_so_far_curve(self) -> list[float | None]:
        curve, best = [], None
        for r in self.runs:
            if r.ok and (best is None or r.val_score > best):
                best = r.val_score
            curve.append(best)
        return curve

    def best_per_model(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for r in self.successful():
            out[r.model] = max(out.get(r.model, float("-inf")), r.val_score)
        return {m: round(s, 4) for m, s in sorted(out.items(), key=lambda kv: -kv[1])}

    def summary(self, last: int = 10) -> dict[str, Any]:
        """Compact view for the agent: recent runs, best run, best score per model."""
        best = self.best()
        return {
            "n_runs": len(self.runs),
            "best_run": _short(best) if best else None,
            "best_val_score_per_model": self.best_per_model(),
            "recent_runs": [_short(r) for r in self.runs[-last:]],
        }


def _short(r: RunRecord) -> dict[str, Any]:
    if not r.ok:
        return {"run_id": r.run_id, "model": r.model, "params": r.params, "error": r.error}
    return {"run_id": r.run_id, "model": r.model, "params": r.params,
            "val_score": round(r.val_score, 4), "train_score": round(r.train_score, 4),
            "overfit_gap": round(r.overfit_gap, 4)}
