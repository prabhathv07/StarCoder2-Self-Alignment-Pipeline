"""Evaluation helpers: parameter counts, held-out loss/perplexity, samples."""

from __future__ import annotations

import math


def count_parameters(model) -> dict:
    """Trainable vs total parameter counts for any ``parameters()`` model."""
    trainable = 0
    total = 0
    for param in model.parameters():
        count = param.numel()
        total += count
        if param.requires_grad:
            trainable += count
    return {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": (100.0 * trainable / total) if total else 0.0,
    }


def perplexity_from_loss(loss: float) -> float:
    return math.exp(min(loss, 100.0))


def evaluate_loss(model, batches, device: str) -> float:
    """Mean token-level loss over pre-tokenized batches (labels included).

    Weighted by the number of unmasked label tokens so short examples do not
    dominate. Requires torch; imported lazily.
    """
    import torch

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in batches:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["labels"]
            # Shift so each position predicts the next token, matching the
            # model's internal loss, then weight by supervised tokens.
            token_count = int((labels[:, 1:] != -100).sum().item())
            if token_count == 0:
                continue
            loss = model(**batch).loss
            total_loss += float(loss.item()) * token_count
            total_tokens += token_count
    if total_tokens == 0:
        raise ValueError("Evaluation batches contain no supervised tokens")
    return total_loss / total_tokens


def generate_samples(model, tokenizer, prompts: list[str], device: str,
                     max_new_tokens: int) -> list[dict]:
    """Greedy generations for qualitative before/after comparison."""
    import torch

    model.eval()
    samples = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completion = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        samples.append({"prompt": prompt, "completion": completion.strip()})
    return samples
