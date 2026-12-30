"""Perplexity vs. context length evaluation for length-extrapolation analysis."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    tokens: Tensor,
    lengths: list[int],
    batch_size: int = 1,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Evaluate cross-entropy loss and perplexity at each context length.

    Args:
        model: Language model returning logits ``(B, L, V)`` or ``(logits, loss)``.
        tokens: 1D tensor of evaluation token IDs.
        lengths: Context lengths to evaluate.
        batch_size: Number of chunks per forward batch.
        device: Target device (defaults to model's parameter device).

    Returns:
        List of dicts with ``length``, ``num_tokens``, ``loss``, and ``perplexity``.
    """
    if tokens.ndim != 1:
        raise ValueError(f"Expected 1D tokens tensor, got shape {tuple(tokens.shape)}")

    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    model.eval()
    results: list[dict[str, Any]] = []

    try:
        for seq_len in lengths:
            n_chunks = (tokens.numel() - 1) // seq_len
            if n_chunks <= 0:
                raise ValueError(
                    f"Not enough tokens ({tokens.numel()}) for context length {seq_len}"
                )

            total_loss = 0.0
            total_tokens = 0

            for start_idx in range(0, n_chunks, batch_size):
                end_idx = min(start_idx + batch_size, n_chunks)
                batch_x = []
                batch_y = []
                for chunk_idx in range(start_idx, end_idx):
                    offset = chunk_idx * seq_len
                    chunk = tokens[offset : offset + seq_len + 1]
                    batch_x.append(chunk[:-1])
                    batch_y.append(chunk[1:])

                x = torch.stack(batch_x, dim=0).to(device)
                y = torch.stack(batch_y, dim=0).to(device)

                out = model(x)
                logits = out[0] if isinstance(out, tuple) else out
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    reduction="sum",
                )
                total_loss += float(loss.item())
                total_tokens += y.numel()

            mean_loss = total_loss / total_tokens
            results.append(
                {
                    "length": seq_len,
                    "num_tokens": total_tokens,
                    "loss": mean_loss,
                    "perplexity": math.exp(min(mean_loss, 20.0)),
                }
            )
    finally:
        if was_training:
            model.train()

    return results
