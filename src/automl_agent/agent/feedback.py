"""Turn a tool result into the short tool message the LLM sees."""
import json
from typing import Any

DROP = {"metric"}  # already in the intro


def tool_feedback(result: dict[str, Any]) -> str:
    compact = {k: v for k, v in result.items() if k not in DROP}
    return json.dumps(compact, separators=(",", ":"), default=str)
