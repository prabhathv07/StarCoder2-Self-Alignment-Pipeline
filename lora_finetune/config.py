"""Configuration for the LoRA instruction fine-tuning pipeline.

Heavy dependencies (torch / transformers / peft) are intentionally not
imported here so config validation and dataset handling stay testable in a
plain Python environment.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Module-name suffixes that are sensible LoRA targets across the model
# families this pipeline is used with. "auto" resolves against the loaded
# model so the same config works for GPT-2-style and StarCoder2-style models.
KNOWN_TARGET_SUFFIXES = (
    "c_attn",  # GPT-2 fused QKV
    "c_proj",  # GPT-2 attention / MLP projection
    "q_proj",  # StarCoder2 / Llama-style attention
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass
class LoRAConfig:
    """All knobs for one fine-tuning run. Defaults are CPU-smoke sized."""

    base_model: str = "distilgpt2"
    dataset_path: str = "data/lora_sample.jsonl"
    output_dir: str = "outputs/lora-adapter"
    # LoRA hyper-parameters
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["auto"])
    # Training hyper-parameters
    learning_rate: float = 2e-4
    num_epochs: float = 3.0
    max_steps: int = -1  # -1 = derive from epochs
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    max_length: int = 256
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 5
    # Data / reproducibility
    eval_ratio: float = 0.2
    seed: int = 42
    num_generation_prompts: int = 3
    max_new_tokens: int = 60

    def validate(self) -> LoRAConfig:
        if not self.base_model.strip():
            raise ValueError("base_model must not be empty")
        if not self.dataset_path.strip():
            raise ValueError("dataset_path must not be empty")
        if self.lora_r <= 0:
            raise ValueError("lora_r must be positive")
        if self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be positive")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be in [0, 1)")
        if not self.target_modules or any(not m.strip() for m in self.target_modules):
            raise ValueError("target_modules must be a non-empty list of names")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        if self.max_steps == 0 or self.max_steps < -1:
            raise ValueError("max_steps must be -1 or a positive integer")
        if self.per_device_batch_size <= 0:
            raise ValueError("per_device_batch_size must be positive")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.max_length < 16:
            raise ValueError("max_length must be at least 16")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if not 0.0 < self.eval_ratio < 1.0:
            raise ValueError("eval_ratio must be in (0, 1) so a held-out split exists")
        if self.num_generation_prompts < 0:
            raise ValueError("num_generation_prompts must be >= 0")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json_file(cls, path: str | Path) -> LoRAConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data).validate()


def resolve_target_modules(model, requested: list[str]) -> list[str]:
    """Resolve ``["auto"]`` (or explicit names) against a model's modules.

    Works with any object exposing ``named_modules()``; unit tests use a fake.
    Explicit names are returned as-is after checking at least one module ends
    with each requested suffix, so typos fail loudly instead of silently
    training nothing.
    """
    module_names = [name for name, _ in model.named_modules()]
    suffixes_present = {
        name.rsplit(".", 1)[-1] for name in module_names if name
    }
    if requested == ["auto"]:
        resolved = [s for s in KNOWN_TARGET_SUFFIXES if s in suffixes_present]
        if not resolved:
            raise ValueError(
                "Could not auto-detect LoRA target modules; "
                f"model suffixes seen: {sorted(suffixes_present)[:20]}"
            )
        return resolved
    missing = [m for m in requested if m not in suffixes_present]
    if missing:
        raise ValueError(f"Target modules not found in model: {missing}")
    return list(requested)


def build_peft_config(config: LoRAConfig, target_modules: list[str]):
    """Create a PEFT ``LoraConfig``. Imports peft lazily (optional dep)."""
    from peft import LoraConfig as PeftLoraConfig
    from peft import TaskType

    return PeftLoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
