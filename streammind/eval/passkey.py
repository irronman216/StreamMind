"""Passkey retrieval benchmark for long-range exact recall."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


def make_passkey_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    depth: float = 0.5,
    marker_token: int = 0,
    seed: int = 42,
) -> tuple[Tensor, Tensor]:
    """Build a synthetic token-level passkey retrieval batch.

    Places ``[marker_token, key_token]`` at ``depth * (seq_len - 3)`` amidst
    filler tokens in ``[1, vocab_size)``, and ends with ``marker_token`` so
    the model must predict ``key_token`` at the final position.
    """
    if seq_len < 4:
        raise ValueError(f"seq_len must be >= 4, got {seq_len}")
    if vocab_size < 4:
        raise ValueError(f"vocab_size must be >= 4, got {vocab_size}")
    if not (0.0 <= depth <= 1.0):
        raise ValueError(f"depth must be in [0, 1], got {depth}")

    gen = torch.Generator().manual_seed(seed)
    # Use tokens >= 1 for keys and fillers so marker_token (0) is unambiguous.
    inputs = torch.randint(1, vocab_size, (batch_size, seq_len), generator=gen)
    keys = torch.randint(1, vocab_size, (batch_size,), generator=gen)

    pos = min(int(depth * (seq_len - 3)), seq_len - 3)
    inputs[:, pos] = marker_token
    inputs[:, pos + 1] = keys
    inputs[:, -1] = marker_token
    return inputs, keys


@torch.no_grad()
def evaluate_passkey(
    model: nn.Module,
    seq_lengths: list[int],
    vocab_size: int,
    depths: tuple[float, ...] = (0.1, 0.5, 0.9),
    num_trials: int = 16,
    marker_token: int = 0,
    seed: int = 42,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Evaluate passkey retrieval accuracy across sequence lengths and depths."""
    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    model.eval()
    results: list[dict[str, Any]] = []

    try:
        for seq_len in seq_lengths:
            for depth in depths:
                inputs, keys = make_passkey_batch(
                    batch_size=num_trials,
                    seq_len=seq_len,
                    vocab_size=vocab_size,
                    depth=depth,
                    marker_token=marker_token,
                    seed=seed + seq_len + int(depth * 100),
                )
                out = model(inputs.to(device))
                logits = out[0] if isinstance(out, tuple) else out
                preds = logits[:, -1, :].argmax(dim=-1).cpu()
                acc = float((preds == keys).float().mean().item())
                results.append(
                    {
                        "length": seq_len,
                        "depth": depth,
                        "num_trials": num_trials,
                        "accuracy": acc,
                    }
                )
    finally:
        if was_training:
            model.train()

    return results
