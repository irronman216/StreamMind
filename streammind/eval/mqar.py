"""Multi-Query Associative Recall (MQAR) synthetic benchmark."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


def make_mqar_batch(
    batch_size: int,
    seq_len: int,
    num_kv_pairs: int,
    vocab_size: int,
    seed: int = 42,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate a synthetic MQAR batch.

    Sequence layout:
        ``[k_1, v_1, ..., k_m, v_m, <filler...>, q_1, q_2, ..., q_m]``
    where ``q_j`` is a permutation of ``k_1..k_m`` and the target at each
    query position is its corresponding value ``v_j``.

    Returns:
        ``(inputs, targets, query_mask)`` all of shape ``(batch_size, seq_len)``.
    """
    min_len = 3 * num_kv_pairs
    if seq_len < min_len:
        raise ValueError(f"seq_len ({seq_len}) must be >= 3 * num_kv_pairs ({min_len})")
    if vocab_size < 2 * num_kv_pairs + 2:
        raise ValueError(
            f"vocab_size ({vocab_size}) too small for {num_kv_pairs} distinct key/value pairs"
        )

    gen = torch.Generator().manual_seed(seed)
    filler_token = 0
    # Disjoint key and value token pools: keys in [1, mid), values in [mid, vocab_size).
    mid = vocab_size // 2
    inputs = torch.full((batch_size, seq_len), filler_token, dtype=torch.long)
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    query_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)

    query_start = seq_len - num_kv_pairs
    for b in range(batch_size):
        keys = torch.randperm(mid - 1, generator=gen)[:num_kv_pairs] + 1
        vals = torch.randint(mid, vocab_size, (num_kv_pairs,), generator=gen)

        for i in range(num_kv_pairs):
            inputs[b, 2 * i] = keys[i]
            inputs[b, 2 * i + 1] = vals[i]

        perm = torch.randperm(num_kv_pairs, generator=gen)
        inputs[b, query_start:] = keys[perm]
        targets[b, query_start:] = vals[perm]
        query_mask[b, query_start:] = True

    return inputs, targets, query_mask


@torch.no_grad()
def evaluate_mqar(
    model: nn.Module,
    seq_len: int,
    num_kv_pairs: int,
    vocab_size: int,
    num_trials: int = 16,
    seed: int = 42,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate MQAR exact-match accuracy across all queried keys."""
    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    model.eval()

    try:
        inputs, targets, query_mask = make_mqar_batch(
            batch_size=num_trials,
            seq_len=seq_len,
            num_kv_pairs=num_kv_pairs,
            vocab_size=vocab_size,
            seed=seed,
        )
        out = model(inputs.to(device))
        logits = out[0] if isinstance(out, tuple) else out
        preds = logits.argmax(dim=-1).cpu()
        correct = (preds[query_mask] == targets[query_mask]).float().mean().item()
        return {
            "seq_len": seq_len,
            "num_kv_pairs": num_kv_pairs,
            "num_trials": num_trials,
            "accuracy": float(correct),
        }
    finally:
        if was_training:
            model.train()
