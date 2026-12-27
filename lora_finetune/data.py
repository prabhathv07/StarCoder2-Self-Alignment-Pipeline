"""Dataset loading, formatting, splitting, and tokenization.

The pipeline's own instruction data (``sample_outputs/ts_i2r_output.jsonl``)
already uses ``{"instruction": ..., "response": ...}`` records, so that is
the primary format. ``prompt``/``completion`` and ``input``/``output`` are
accepted as aliases. Extra fields (seed, concepts, ...) are ignored.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"
_FIELD_ALIASES = (("instruction", "response"), ("prompt", "completion"), ("input", "output"))


@dataclass(frozen=True)
class InstructionExample:
    instruction: str
    response: str


def format_prompt(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(instruction=instruction.strip())


def format_example(example: InstructionExample, eos_token: str = "") -> str:
    return format_prompt(example.instruction) + example.response.strip() + eos_token


def load_jsonl(path: str | Path) -> list[InstructionExample]:
    examples: list[InstructionExample] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            pair = None
            for instruction_key, response_key in _FIELD_ALIASES:
                if instruction_key in record and response_key in record:
                    pair = (record[instruction_key], record[response_key])
                    break
            if pair is None:
                raise ValueError(
                    f"{path}:{line_number}: expected instruction/response fields, "
                    f"got keys {sorted(record)}"
                )
            instruction, response = str(pair[0]).strip(), str(pair[1]).strip()
            if instruction and response:
                examples.append(InstructionExample(instruction, response))
    if not examples:
        raise ValueError(f"No usable instruction/response records in {path}")
    return examples


def split_examples(
    examples: list[InstructionExample], eval_ratio: float, seed: int
) -> tuple[list[InstructionExample], list[InstructionExample]]:
    """Deterministic train/held-out split; held-out always has >= 1 example."""
    if len(examples) < 2:
        raise ValueError("Need at least 2 examples to create a held-out split")
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    eval_count = max(1, round(len(shuffled) * eval_ratio))
    eval_count = min(eval_count, len(shuffled) - 1)
    return shuffled[eval_count:], shuffled[:eval_count]


def tokenize_example(
    example: InstructionExample, tokenizer, max_length: int
) -> dict[str, list[int]]:
    """Tokenize with prompt tokens masked out of the loss (label = -100).

    ``tokenizer`` only needs ``__call__(text, add_special_tokens=False)``
    returning a mapping with ``input_ids`` and an ``eos_token`` attribute,
    which keeps this unit-testable with a fake tokenizer.
    """
    prompt_ids = tokenizer(format_prompt(example.instruction), add_special_tokens=False)[
        "input_ids"
    ]
    response_ids = tokenizer(
        example.response.strip() + (tokenizer.eos_token or ""), add_special_tokens=False
    )["input_ids"]
    input_ids = (prompt_ids + response_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + response_ids)[:max_length]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}
