"""LLM backend that runs a Hugging Face Qwen model locally with transformers (default Qwen/Qwen3-4B).

Tools are passed to the Qwen chat template, thinking is turned off with
enable_thinking=False, and the generated text is parsed by the shared
tool_call_parser. Weights are cached under the project (configs/llm.yaml: cache_dir).
"""
import os

from automl_agent.llm.device import DevicePlan, plan_device
from automl_agent.llm.settings import LLMSettings
from automl_agent.llm.tool_call_parser import parse_reply
from automl_agent.llm.types import LLMReply, Message, ToolSpec


def _quant_config(plan: DevicePlan):
    if plan.quantization == "none":
        return None
    from transformers import BitsAndBytesConfig

    if plan.quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=plan.dtype, bnb_4bit_use_double_quant=True)


class TransformersBackend:
    name = "transformers"

    def __init__(self, settings: LLMSettings):
        ts = settings.transformers
        # keep every Hugging Face download (weights, logs) inside the project folder
        os.environ.setdefault("HF_HOME", str(ts.cache_path()))
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.settings = settings
        self.plan = plan_device(ts)
        cache = str(ts.cache_path())
        self.tokenizer = AutoTokenizer.from_pretrained(ts.model, cache_dir=cache)
        self.model = AutoModelForCausalLM.from_pretrained(
            ts.model, cache_dir=cache, dtype=self.plan.dtype,
            device_map=self.plan.device if self.plan.device == "cpu" else "auto",
            quantization_config=_quant_config(self.plan),
            use_kernels=False,  # hub kernels need triton, which has no Windows build
        )
        self.model.eval()

    def _prompt_ids(self, messages: list[Message], tools: list[ToolSpec] | None):
        return self.tokenizer.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=True,
            enable_thinking=self.settings.think, return_tensors="pt", return_dict=True,
        ).to(self.model.device)

    def chat(self, messages: list[Message], tools: list[ToolSpec] | None = None,
             temperature: float | None = None) -> LLMReply:
        import torch

        inputs = self._prompt_ids(messages, tools)
        temp = self.settings.temperature if temperature is None else temperature
        sample = temp > 0
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=self.settings.max_new_tokens, do_sample=sample,
                temperature=temp if sample else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return parse_reply(self.tokenizer.decode(new_tokens, skip_special_tokens=True))
