"""Parse one new point from the command line: JSON, or col=value pairs (easier to type in PowerShell)."""
import json
from typing import Any

import pandas as pd


def _value(text: str) -> Any:
    try:
        return float(text)
    except ValueError:
        return text


def parse_row(text: str) -> pd.DataFrame:
    """'{"a": 1, "b": "x"}' or 'a=1,b=x' -> one-row DataFrame."""
    text = text.strip()
    if text.startswith("{"):
        return pd.DataFrame([json.loads(text)])
    pairs = [p.split("=", 1) for p in text.split(",") if p.strip()]
    if any(len(p) != 2 for p in pairs):
        raise ValueError(f"cannot read the row {text!r}: use JSON or col=value,col2=value")
    return pd.DataFrame([{k.strip(): _value(v.strip()) for k, v in pairs}])
