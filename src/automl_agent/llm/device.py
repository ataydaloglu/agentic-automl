"""Pick device, dtype and quantization for the transformers backend.

"auto" rules:
- device: cuda if a CUDA GPU is available, else cpu.
- dtype: bfloat16 on GPUs that support it, else float16 on GPU, float32 on CPU.
- quantization: none if the model fits in GPU memory at 16 bit (with headroom),
  else 4bit (bitsandbytes NF4). A 4B model needs ~8 GB at 16 bit and ~3 GB at 4 bit,
  so a 4 GB laptop GPU gets 4bit. On CPU there is no quantization.
"""
from dataclasses import dataclass
from typing import Any

from automl_agent.llm.settings import TransformersSettings

HEADROOM = 1.2  # KV cache and activations


@dataclass
class DevicePlan:
    device: str
    dtype: Any            # torch.dtype
    quantization: str     # none | 4bit | 8bit
    gpu_name: str | None = None
    gpu_memory_gb: float | None = None

    def describe(self) -> str:
        gpu = f" ({self.gpu_name}, {self.gpu_memory_gb:.1f} GB)" if self.gpu_name else ""
        return f"device={self.device}{gpu}, dtype={str(self.dtype).removeprefix('torch.')}, quant={self.quantization}"


def estimate_params_billion(model_name: str) -> float:
    """Rough size from the name (e.g. Qwen3-4B -> 4.0); 8 if unknown."""
    import re

    m = re.search(r"(\d+(?:\.\d+)?)\s*[Bb]\b", model_name)
    return float(m.group(1)) if m else 8.0


def plan_device(s: TransformersSettings) -> DevicePlan:
    import torch

    cuda = torch.cuda.is_available()
    device = ("cuda" if cuda else "cpu") if s.device == "auto" else s.device
    gpu_name = gpu_gb = None
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        gpu_name, gpu_gb = props.name, props.total_memory / 1024**3

    if s.dtype != "auto":
        dtype = getattr(torch, s.dtype)
    elif device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    quant = s.quantization
    if quant == "auto":
        needed_gb = estimate_params_billion(s.model) * 2 * HEADROOM
        quant = "4bit" if device == "cuda" and gpu_gb is not None and gpu_gb < needed_gb else "none"
    if device == "cpu":
        quant = "none"
    return DevicePlan(device, dtype, quant, gpu_name, gpu_gb)
