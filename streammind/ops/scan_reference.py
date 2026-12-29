"""Reference sequential selective scan in pure PyTorch.

This implementation is the correctness oracle for parallel PyTorch scans
and custom Triton/CUDA kernels.
"""

from __future__ import annotations

import torch
from torch import Tensor


def selective_scan_ref(
    x: Tensor,
    delta: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor | None = None,
    initial_state: Tensor | None = None,
    return_final_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Compute the selective state space scan sequentially over time.

    Discretization:
        Abar_t = exp(delta_t * A)
        Bbar_t * x_t = (delta_t * x_t) * B_t
        h_t = Abar_t * h_{t-1} + Bbar_t * x_t
        y_t = sum_n(C_t * h_t) + D * x_t

    Args:
        x: Input sequence of shape ``(batch, length, d_inner)``.
        delta: Step sizes of shape ``(batch, length, d_inner)``.
        A: Diagonal state transition matrix of shape ``(d_inner, d_state)``.
        B: Input-dependent input projection of shape ``(batch, length, d_state)``.
        C: Input-dependent output projection of shape ``(batch, length, d_state)``.
        D: Optional skip connection weights of shape ``(d_inner,)``.
        initial_state: Optional initial hidden state of shape ``(batch, d_inner, d_state)``.
        return_final_state: If True, also return the final hidden state.

    Returns:
        Output tensor of shape ``(batch, length, d_inner)`` (in ``x.dtype``),
        or ``(output, final_state)`` when ``return_final_state=True``.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected x to be 3D (B, L, D), got shape {tuple(x.shape)}")
    batch, length, d_inner = x.shape
    d_state = A.shape[1]

    if delta.shape != (batch, length, d_inner):
        raise ValueError(f"Expected delta shape {(batch, length, d_inner)}, got {tuple(delta.shape)}")
    if A.shape != (d_inner, d_state):
        raise ValueError(f"Expected A shape {(d_inner, d_state)}, got {tuple(A.shape)}")
    if B.shape != (batch, length, d_state):
        raise ValueError(f"Expected B shape {(batch, length, d_state)}, got {tuple(B.shape)}")
    if C.shape != (batch, length, d_state):
        raise ValueError(f"Expected C shape {(batch, length, d_state)}, got {tuple(C.shape)}")
    if D is not None and D.shape != (d_inner,):
        raise ValueError(f"Expected D shape {(d_inner,)}, got {tuple(D.shape)}")
    if initial_state is not None and initial_state.shape != (batch, d_inner, d_state):
        raise ValueError(
            f"Expected initial_state shape {(batch, d_inner, d_state)}, got {tuple(initial_state.shape)}"
        )

    out_dtype = x.dtype
    # Accumulate in fp32 for stability (preserve fp64 for gradcheck).
    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    x_f = x.to(acc_dtype)
    delta_f = delta.to(acc_dtype)
    A_f = A.to(acc_dtype)
    B_f = B.to(acc_dtype)
    C_f = C.to(acc_dtype)

    if initial_state is None:
        h = torch.zeros((batch, d_inner, d_state), device=x.device, dtype=acc_dtype)
    else:
        h = initial_state.to(acc_dtype).clone()

    # Precompute discretized per-step terms: (B, L, D, N)
    delta_A = torch.exp(delta_f.unsqueeze(-1) * A_f)
    delta_B_x = (delta_f * x_f).unsqueeze(-1) * B_f.unsqueeze(2)

    ys: list[Tensor] = []
    for t in range(length):
        h = delta_A[:, t] * h + delta_B_x[:, t]
        y_t = (h * C_f[:, t].unsqueeze(1)).sum(dim=-1)
        ys.append(y_t)

    if length == 0:
        y = torch.empty((batch, 0, d_inner), device=x.device, dtype=acc_dtype)
    else:
        y = torch.stack(ys, dim=1)

    if D is not None:
        y = y + x_f * D.to(acc_dtype)

    y = y.to(out_dtype)
    if return_final_state:
        return y, h
    return y
