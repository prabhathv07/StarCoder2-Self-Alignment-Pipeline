"""Unit tests for the LoRA pipeline. Heavy deps are optional: tests that need
torch/peft skip cleanly when they are not installed."""

import json
import math

import pytest

from lora_finetune.config import LoRAConfig, build_peft_config, resolve_target_modules
from lora_finetune.data import (
    InstructionExample,
    format_example,
    format_prompt,
    load_jsonl,
    split_examples,
    tokenize_example,
)
from lora_finetune.evaluate import count_parameters, perplexity_from_loss


def test_format_prompt_and_example():
    example = InstructionExample("Write add.", "function add() {}")
    assert format_prompt("Write add.") == "### Instruction:\nWrite add.\n\n### Response:\n"
    assert format_example(example, eos_token="<eos>").endswith("function add() {}<eos>")


def test_load_jsonl_aliases_and_extra_fields(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"seed": "x", "concepts": ["a"],
                            "instruction": "Do A", "response": "code A"}),
                json.dumps({"prompt": "Do B", "completion": "code B"}),
                json.dumps({"input": "Do C", "output": "code C"}),
                json.dumps({"instruction": "  ", "response": "skipped"}),
                "",
            ]
        ),
        encoding="utf-8",
    )
    examples = load_jsonl(path)
    assert [e.instruction for e in examples] == ["Do A", "Do B", "Do C"]


def test_load_jsonl_rejects_bad_records(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"foo": "bar"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="instruction/response"):
        load_jsonl(path)


def test_split_is_deterministic_and_keeps_held_out():
    examples = [InstructionExample(f"i{n}", f"r{n}") for n in range(32)]
    train_a, eval_a = split_examples(examples, 0.2, seed=42)
    train_b, eval_b = split_examples(examples, 0.2, seed=42)
    assert (train_a, eval_a) == (train_b, eval_b)
    assert len(eval_a) == 6 and len(train_a) == 26
    assert not set(train_a) & set(eval_a)


class FakeTokenizer:
    eos_token = "<eos>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 97 for c in text]}


def test_tokenize_masks_prompt_labels():
    example = InstructionExample("Hi", "Yo")
    features = tokenize_example(example, FakeTokenizer(), max_length=512)
    prompt_len = len(format_prompt("Hi"))
    assert features["labels"][:prompt_len] == [-100] * prompt_len
    assert features["labels"][prompt_len:] == features["input_ids"][prompt_len:]
    assert len(features["attention_mask"]) == len(features["input_ids"])


def test_tokenize_truncates_to_max_length():
    example = InstructionExample("x" * 100, "y" * 100)
    features = tokenize_example(example, FakeTokenizer(), max_length=32)
    assert len(features["input_ids"]) == 32
    assert len(features["labels"]) == 32


@pytest.mark.parametrize(
    "overrides",
    [
        {"lora_r": 0},
        {"lora_alpha": -1},
        {"lora_dropout": 1.0},
        {"target_modules": []},
        {"learning_rate": 0},
        {"eval_ratio": 0},
        {"eval_ratio": 1},
        {"max_steps": 0},
        {"base_model": " "},
    ],
)
def test_config_validation_rejects_bad_values(overrides):
    with pytest.raises(ValueError):
        LoRAConfig(**overrides).validate()


def test_config_from_json_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"lora_r": 16, "target_modules": ["q_proj", "v_proj"]}))
    config = LoRAConfig.from_json_file(path)
    assert config.lora_r == 16
    assert config.target_modules == ["q_proj", "v_proj"]
    path.write_text(json.dumps({"nope": 1}))
    with pytest.raises(ValueError, match="Unknown config keys"):
        LoRAConfig.from_json_file(path)


class FakeParam:
    def __init__(self, count, requires_grad):
        self._count = count
        self.requires_grad = requires_grad

    def numel(self):
        return self._count


class FakeModel:
    def __init__(self, module_names):
        self._module_names = module_names

    def named_modules(self):
        return [(name, object()) for name in self._module_names]

    def parameters(self):
        return iter([FakeParam(1000, False), FakeParam(10, True), FakeParam(5, True)])


def test_resolve_target_modules_auto_gpt2_and_starcoder2():
    gpt2 = FakeModel(["transformer.h.0.attn.c_attn", "transformer.h.0.attn.c_proj"])
    assert resolve_target_modules(gpt2, ["auto"]) == ["c_attn", "c_proj"]
    starcoder = FakeModel(["model.layers.0.self_attn.q_proj",
                           "model.layers.0.self_attn.v_proj",
                           "model.layers.0.mlp.gate_proj"])
    assert resolve_target_modules(starcoder, ["auto"]) == ["q_proj", "v_proj", "gate_proj"]


def test_resolve_target_modules_explicit_and_missing():
    model = FakeModel(["a.q_proj", "a.v_proj"])
    assert resolve_target_modules(model, ["q_proj"]) == ["q_proj"]
    with pytest.raises(ValueError, match="not found"):
        resolve_target_modules(model, ["k_proj"])


def test_count_parameters_and_perplexity():
    counts = count_parameters(FakeModel([]))
    assert counts["trainable_parameters"] == 15
    assert counts["total_parameters"] == 1015
    assert counts["trainable_percent"] == pytest.approx(100 * 15 / 1015)
    assert perplexity_from_loss(0.0) == 1.0
    assert perplexity_from_loss(math.log(10)) == pytest.approx(10.0)


def test_build_peft_config_when_peft_installed():
    pytest.importorskip("peft")
    config = LoRAConfig(lora_r=4, lora_alpha=8, lora_dropout=0.1)
    peft_config = build_peft_config(config, ["q_proj", "v_proj"])
    assert peft_config.r == 4
    assert peft_config.lora_alpha == 8
    assert peft_config.lora_dropout == 0.1
    assert set(peft_config.target_modules) == {"q_proj", "v_proj"}
