"""A short, meaningful overfitting signal for the latest run.

Tree models almost always reach train score ~1.0, so a fixed gap threshold fires on
every run and tells the agent nothing. Instead the latest run is compared:
- with the previous run of the same model: did the gap grow while val fell (overfitting
  more), or shrink while val rose (simplifying helped)?
- on a model's first run, with the other models: is its gap far above theirs?
Returns one sentence (with how to simplify that model) or None when nothing stands out.
"""
from statistics import median
from typing import Any

from automl_agent.models.simplify import simplify_hint

GAP_CHANGE = 0.02     # gap change that counts as real
VAL_CHANGE = 0.002    # val change that counts as real
GAP_ABOVE_OTHERS = 0.08


def overfit_note(rows: list[dict[str, Any]]) -> str | None:
    """rows: run_id, model, val, gap (error rows skipped), oldest first."""
    ok = [r for r in rows if not r.get("error") and r.get("gap") is not None]
    if not ok:
        return None
    last = ok[-1]
    m, rid = last["model"], last["run_id"]
    prev = next((r for r in reversed(ok[:-1]) if r["model"] == m), None)
    if prev:
        dgap, dval = last["gap"] - prev["gap"], last["val"] - prev["val"]
        change = (f"run {rid} {m}: gap {prev['gap']:.3f} -> {last['gap']:.3f}, "
                  f"val {prev['val']:.4f} -> {last['val']:.4f} (vs run {prev['run_id']})")
        if dgap > GAP_CHANGE and dval < -VAL_CHANGE:
            return f"Overfit check: {change}. It overfits MORE. Make {m} simpler: {simplify_hint(m)}."
        if dgap < -GAP_CHANGE and dval > VAL_CHANGE:
            return f"Overfit check: {change}. Simpler settings HELPED; keep going in that direction."
        if dgap < -GAP_CHANGE and dval < -VAL_CHANGE:
            return f"Overfit check: {change}. Too simple now (val fell); go back part of the way."
        return None
    others = [r["gap"] for r in ok if r["model"] != m]
    if len(others) >= 2 and last["gap"] > median(others) + GAP_ABOVE_OTHERS:
        return (f"Overfit check: run {rid} {m} gap {last['gap']:.3f} is far above other models "
                f"(median {median(others):.3f}). If you tune {m}, make it simpler: {simplify_hint(m)}.")
    return None
