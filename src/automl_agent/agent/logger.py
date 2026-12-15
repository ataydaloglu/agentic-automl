"""Log every agent step (LLM output, reason, tool call, tool result) as JSON lines under results/runs/<run_name>/.

summary() also writes episode.md, a readable step-by-step table of the run (agent/episode.py).
"""
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from automl_agent.agent.episode import write_episode
from automl_agent.config import RESULTS


class RunLogger:
    def __init__(self, run_name: str, root: Path = RESULTS / "runs"):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe = re.sub(r'[<>:"/\\|?*]', "-", run_name)  # e.g. "qwen3:4b" is not a valid Windows folder name
        self.dir = root / f"{stamp}_{safe}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.steps = self.dir / "steps.jsonl"

    def step(self, **record: Any) -> None:
        with self.steps.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def summary(self, data: dict[str, Any]) -> Path:
        path = self.dir / "summary.json"
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        write_episode(self.dir, json.loads(json.dumps(data, default=str)))
        return path
