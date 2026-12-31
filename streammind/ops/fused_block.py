"""Autotuned Triton scan configs and fused block helpers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from streammind.ops.scan_triton_fwd import HAS_TRITON, selective_scan_triton_fwd

if HAS_TRITON:
    import triton

    TRITON_SCAN_CONFIGS = [
        triton.Config({"BLOCK_L": 32}, num_warps=2),
        triton.Config({"BLOCK_L": 64}, num_warps=4),
        triton.Config({"BLOCK_L": 128}, num_warps=4),
        triton.Config({"BLOCK_L": 128}, num_warps=8),
    ]
else:
    TRITON_SCAN_CONFIGS = []


def fused_causal_conv_silu(
    x_branch: Tensor,
    conv_weight: Tensor,
    conv_bias: Tensor | None = None,
) -> Tensor:
    """Apply causal depthwise conv1d followed by SiLU activation.

    Args:
        x_branch: Tensor of shape ``(batch, length, d_inner)``.
        conv_weight: Depthwise conv weight of shape ``(d_inner, 1, d_conv)``.
        conv_bias: Optional bias of shape ``(d_inner,)``.
    """
    seq_len = x_branch.shape[1]
    d_conv = conv_weight.shape[-1]
    out = F.conv1d(
        x_branch.transpose(1, 2),
        conv_weight,
        bias=conv_bias,
        padding=d_conv - 1,
        groups=conv_weight.shape[0],
    )[:, :, :seq_len].transpose(1, 2)
    return F.silu(out)


def selective_scan_triton_tuned(
    x: Tensor,
    delta: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor | None = None,
    block_l: int = 64,
) -> Tensor:
    """Run Triton forward scan with configurable chunk size for tuning sweeps."""
    return selective_scan_triton_fwd(
        x, delta, A, B, C, D=D, block_l=block_l, return_final_state=False
    )  # type: ignore[return-value]
