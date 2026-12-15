"""Load LLM settings from configs/llm.yaml."""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from automl_agent.config import PROJECT_ROOT

LLM_CONFIG = PROJECT_ROOT / "configs" / "llm.yaml"


@dataclass
class OllamaSettings:
    model: str = "qwen3:4b"
    host: str = "http://localhost:11434"
    num_ctx: int = 8192        # context window; thinking models need room for prompt + reasoning


@dataclass
class TransformersSettings:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    cache_dir: str = "models/huggingface"
    device: str = "auto"
    dtype: str = "auto"
    quantization: str = "auto"

    def cache_path(self) -> Path:
        p = Path(self.cache_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass
class LLMSettings:
    backend: str = "ollama"
    temperature: float = 0.2
    seed: int | None = None    # sampling seed (Ollama); vary it to repeat a run with different sampling
    max_new_tokens: int = 1024
    think: bool = False
    ollama: OllamaSettings = field(default_factory=OllamaSettings)
    transformers: TransformersSettings = field(default_factory=TransformersSettings)


def load_llm_settings(path: Path = LLM_CONFIG, **overrides) -> LLMSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {} if path.exists() else {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    settings = LLMSettings(
        ollama=OllamaSettings(**raw.pop("ollama", {})),
        transformers=TransformersSettings(**raw.pop("transformers", {})),
        **raw,
    )
    if settings.backend not in ("ollama", "transformers"):
        raise ValueError(f"Unknown LLM backend '{settings.backend}' (use ollama or transformers)")
    return settings
