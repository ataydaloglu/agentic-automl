"""Build the LLM backend named in configs/llm.yaml (or an override)."""
from automl_agent.llm.base import LLMBackend
from automl_agent.llm.settings import LLMSettings, load_llm_settings


def make_backend(settings: LLMSettings | None = None, backend: str | None = None) -> LLMBackend:
    settings = settings or load_llm_settings(backend=backend)
    if backend:
        settings.backend = backend
    if settings.backend == "ollama":
        from automl_agent.llm.ollama_client import OllamaBackend
        return OllamaBackend(settings)
    from automl_agent.llm.transformers_backend import TransformersBackend
    return TransformersBackend(settings)
