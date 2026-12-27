"""LoRA instruction fine-tuning entry point.

Example (CPU smoke run on the bundled sample fixture)::

    python -m lora_finetune.train \
        --base-model distilgpt2 \
        --dataset-path data/lora_sample.jsonl \
        --output-dir outputs/lora-adapter \
        --max-steps 30

Example (the pipeline's own generated instruction data, GPU recommended)::

    python -m lora_finetune.train \
        --base-model bigcode/starcoder2-3b \
        --dataset-path sample_outputs/ts_i2r_output.jsonl \
        --output-dir outputs/starcoder2-lora \
        --num-epochs 2 --per-device-batch-size 4

Only the LoRA adapter (plus ``metrics.json``) is written to the output
directory; base-model weights are never copied or committed.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from .config import LoRAConfig, build_peft_config, resolve_target_modules
from .data import format_prompt, load_jsonl, split_examples, tokenize_example
from .evaluate import (
    count_parameters,
    evaluate_loss,
    generate_samples,
    perplexity_from_loss,
)


def _collate(features: list[dict], pad_token_id: int) -> dict:
    import torch

    max_len = max(len(f["input_ids"]) for f in features)
    input_ids, labels, attention_mask = [], [], []
    for feature in features:
        pad = max_len - len(feature["input_ids"])
        input_ids.append(feature["input_ids"] + [pad_token_id] * pad)
        labels.append(feature["labels"] + [-100] * pad)
        attention_mask.append(feature["attention_mask"] + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def _batches(features: list[dict], batch_size: int, pad_token_id: int) -> list[dict]:
    return [
        _collate(features[i:i + batch_size], pad_token_id)
        for i in range(0, len(features), batch_size)
    ]


def run(config: LoRAConfig) -> dict:
    """Train a LoRA adapter and return the metrics dict (also saved to disk)."""
    import torch
    from peft import get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    config.validate()
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    examples = load_jsonl(config.dataset_path)
    train_examples, eval_examples = split_examples(examples, config.eval_ratio, config.seed)

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(config.base_model)
    model.config.use_cache = False
    target_modules = resolve_target_modules(model, config.target_modules)
    model = get_peft_model(model, build_peft_config(config, target_modules))
    model.to(device)
    parameters = count_parameters(model)

    train_features = [tokenize_example(e, tokenizer, config.max_length) for e in train_examples]
    eval_features = [tokenize_example(e, tokenizer, config.max_length) for e in eval_examples]
    eval_batches = _batches(eval_features, config.per_device_batch_size, tokenizer.pad_token_id)
    prompts = [format_prompt(e.instruction) for e in eval_examples[:config.num_generation_prompts]]

    # Before: same wrapped model with the adapter disabled = base model.
    with model.disable_adapter():
        loss_before = evaluate_loss(model, eval_batches, device)
        generations_before = generate_samples(
            model, tokenizer, prompts, device, config.max_new_tokens
        )

    # transformers>=5 dropped warmup_ratio; convert to warmup_steps, which
    # older versions accept as well.
    import inspect
    import math

    steps_per_epoch = math.ceil(
        len(train_features)
        / (config.per_device_batch_size * config.gradient_accumulation_steps)
    )
    total_steps = (
        config.max_steps
        if config.max_steps > 0
        else math.ceil(steps_per_epoch * config.num_epochs)
    )
    training_kwargs = {
        "output_dir": str(Path(config.output_dir) / "trainer"),
        "per_device_train_batch_size": config.per_device_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "num_train_epochs": config.num_epochs,
        "max_steps": config.max_steps,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "logging_steps": config.logging_steps,
        "seed": config.seed,
        "report_to": [],
        "save_strategy": "no",
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "use_cpu": (device == "cpu"),
    }
    if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters:
        training_kwargs["warmup_ratio"] = config.warmup_ratio
    else:
        training_kwargs["warmup_steps"] = max(1, round(total_steps * config.warmup_ratio))
    training_args = TrainingArguments(**training_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_features,
        data_collator=lambda feats: _collate(feats, tokenizer.pad_token_id),
    )
    start = time.time()
    train_result = trainer.train()
    train_seconds = time.time() - start

    loss_after = evaluate_loss(model, eval_batches, device)
    generations_after = generate_samples(model, tokenizer, prompts, device, config.max_new_tokens)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)  # adapter only, not base weights
    tokenizer.save_pretrained(output_dir)

    metrics = {
        "config": config.to_dict(),
        "resolved_target_modules": target_modules,
        "device": device,
        "dataset": {
            "path": config.dataset_path,
            "total_examples": len(examples),
            "train_examples": len(train_examples),
            "held_out_examples": len(eval_examples),
        },
        "parameters": parameters,
        "training": {
            "global_steps": train_result.global_step,
            "train_loss": train_result.training_loss,
            "seconds": round(train_seconds, 1),
        },
        "held_out": {
            "loss_before": loss_before,
            "perplexity_before": perplexity_from_loss(loss_before),
            "loss_after": loss_after,
            "perplexity_after": perplexity_from_loss(loss_after),
        },
        "generations_before": generations_before,
        "generations_after": generations_after,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _parse_args(argv: list[str] | None = None) -> LoRAConfig:
    parser = argparse.ArgumentParser(description="LoRA instruction fine-tuning")
    parser.add_argument("--config", help="JSON config file; CLI flags override it")
    defaults = LoRAConfig()
    for name in defaults.__dataclass_fields__:
        flag = "--" + name.replace("_", "-")
        value = getattr(defaults, name)
        if name == "target_modules":
            parser.add_argument(flag, nargs="+", default=None,
                                help="Module suffixes, or 'auto'")
        elif isinstance(value, bool):
            parser.add_argument(flag, action="store_true", default=None)
        else:
            parser.add_argument(flag, type=type(value), default=None)
    args = parser.parse_args(argv)
    config = LoRAConfig.from_json_file(args.config) if args.config else LoRAConfig()
    for name in config.__dataclass_fields__:
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    return config.validate()


def main(argv: list[str] | None = None) -> None:
    metrics = run(_parse_args(argv))
    held_out = metrics["held_out"]
    params = metrics["parameters"]
    print(f"Device: {metrics['device']}")
    print(
        f"Trainable parameters: {params['trainable_parameters']:,} / "
        f"{params['total_parameters']:,} ({params['trainable_percent']:.3f}%)"
    )
    print(
        f"Held-out loss: {held_out['loss_before']:.4f} -> {held_out['loss_after']:.4f} "
        f"(perplexity {held_out['perplexity_before']:.2f} -> "
        f"{held_out['perplexity_after']:.2f})"
    )
    print(f"Adapter + metrics.json written to {metrics['config']['output_dir']}")


if __name__ == "__main__":
    main()
