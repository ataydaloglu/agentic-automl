"""Store each distinct system prompt once, under results/prompts/<hash>.txt.

Manifests and the experiments table refer to a prompt by its short hash, so a
result can always be traced back to the exact text the LLM was given.
"""
import hashlib
from pathlib import Path

from automl_agent.config import RESULTS

PROMPTS_DIR = RESULTS / "prompts"


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def save_prompt(text: str, root: Path | None = None) -> str:
    """Write the prompt if new; return its hash."""
    h = prompt_hash(text)
    root = root or PROMPTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{h}.txt"
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    return h


def load_prompt(h: str, root: Path | None = None) -> str:
    return ((root or PROMPTS_DIR) / f"{h}.txt").read_text(encoding="utf-8")
