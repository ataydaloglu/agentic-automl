"""Validate a requested (model, params) config against the catalog and allowed values.

Never raises on bad input: returns a ValidationResult whose `errors` are short,
specific messages the agent can read and act on (they list what is allowed).
Lenient on harmless formatting: "None"/"null" -> None, "0.1" -> 0.1, 5.0 -> 5,
"true" -> True, model names are case-insensitive with spaces/dashes as underscores.
"""
from dataclasses import dataclass, field
from typing import Any

from automl_agent.models.catalog import CATALOG, model_names
from automl_agent.models.factory import full_params
from automl_agent.models.search_space import space

_MISSING = object()


@dataclass
class ValidationResult:
    ok: bool
    model: str | None = None
    params: dict[str, Any] = field(default_factory=dict)  # full params (defaults filled in) when ok
    errors: list[str] = field(default_factory=list)

    def error_message(self) -> str:
        return "Invalid request: " + " ".join(self.errors)


def normalize_model_name(name: Any) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def _coerce(raw: Any) -> Any:
    if isinstance(raw, str):
        s = raw.strip()
        low = s.lower()
        if low in ("none", "null"):
            return None
        if low in ("true", "false"):
            return low == "true"
        try:
            num = float(s)
            return int(num) if num.is_integer() and "." not in s and "e" not in low else num
        except ValueError:
            return s
    return raw


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b or (isinstance(a, bool) and isinstance(b, bool) and a == b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def match_value(raw: Any, allowed: tuple[Any, ...]) -> Any:
    """Return the allowed value equal to `raw`, or _MISSING."""
    value = _coerce(raw)
    for v in allowed:
        if _same(value, v):
            return v
    return _MISSING


def _fmt(values: tuple[Any, ...]) -> str:
    return "[" + ", ".join("null" if v is None else repr(v) if isinstance(v, str) else str(v).lower()
                           if isinstance(v, bool) else str(v) for v in values) + "]"


def validate_config(task: str, model: Any, params: Any = None) -> ValidationResult:
    if task not in CATALOG:
        return ValidationResult(False, errors=[f"Unknown task '{task}'. Allowed: {list(CATALOG)}."])
    name = normalize_model_name(model) if model is not None else ""
    if name not in CATALOG[task]:
        return ValidationResult(False, errors=[
            f"Unknown model '{model}' for {task}. Allowed models: {model_names(task)}."])
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return ValidationResult(False, name, errors=[
            f"'params' must be a JSON object like {{\"param\": value}}, got {type(params).__name__}."])

    allowed = space(task, name)
    clean, errors = {}, []
    for key, raw in params.items():
        if key not in allowed:
            errors.append(f"Unknown parameter '{key}' for {name}. Allowed parameters: {list(allowed)}.")
            continue
        value = match_value(raw, allowed[key].values)
        if value is _MISSING:
            errors.append(f"Value {raw!r} is not allowed for {name}.{key}. "
                          f"Choose one of {_fmt(allowed[key].values)}.")
        else:
            clean[key] = value
    if errors:
        return ValidationResult(False, name, errors=errors)
    return ValidationResult(True, name, full_params(task, name, clean))
