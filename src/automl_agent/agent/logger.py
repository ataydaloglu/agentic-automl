"""Log every agent step (LLM output, tool call, tool result) as JSON lines under results/runs/<run_name>/."""
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from automl_agent.config import RESULTS


class RunLogger:
    def __init__(self, run_name: str, root: Path = RESULTS / "runs"):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = root / f"{stamp}_{run_name}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.steps = self.dir / "steps.jsonl"

    def step(self, **record: Any) -> None:
        with self.steps.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def summary(self, data: dict[str, Any]) -> Path:
        path = self.dir / "summary.json"
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        return path
