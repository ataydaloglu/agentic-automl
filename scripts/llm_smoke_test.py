"""CLI: check that an LLM backend answers and makes a tool call through the common interface.

Usage: python scripts/llm_smoke_test.py [ollama|transformers]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from automl_agent.llm import make_backend  # noqa: E402

TOOLS = [{
    "type": "function",
    "function": {
        "name": "train_model",
        "description": "Train one model with cross-validation and return its score.",
        "parameters": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "enum": ["logistic_regression", "random_forest", "xgboost"]},
                "params": {"type": "object", "description": "Hyperparameters for the model."},
            },
            "required": ["model", "params"],
        },
    },
}]
MESSAGES = [
    {"role": "system", "content": "You pick machine learning models. Always answer by calling a tool."},
    {"role": "user", "content": "Dataset: 5000 rows, 10 numeric features, binary target, non-linear. "
                                "Train a first model."},
]


def main(backend: str | None) -> None:
    t0 = time.perf_counter()
    llm = make_backend(backend=backend)
    if hasattr(llm, "plan"):
        print("Device plan:", llm.plan.describe())
    t1 = time.perf_counter()
    reply = llm.chat(MESSAGES, TOOLS)
    t2 = time.perf_counter()
    print(f"backend={llm.name} load={t1 - t0:.1f}s reply={t2 - t1:.1f}s")
    print("content:", repr(reply.content[:200]))
    print("tool_calls:", reply.tool_calls)
    print("parse_errors:", reply.parse_errors)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
