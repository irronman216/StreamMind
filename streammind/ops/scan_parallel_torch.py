"""Log-depth parallel associative scan in pure PyTorch.

Uses the associative affine composition operator:
    (a1, b1) o (a2, b2) = (a1 * a2, a2 * b1 + b2)
to compute the selective scan in O(log L) sequential steps.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _associative_scan_log_depth(a: Tensor, b: Tensor) -> Tensor:
    """Compute inclusive affine scan h_t = a_t * h_{t-1} + b_t in O(log L) steps.

    Args:
        a: Transition coefficients of shape ``(batch, length, d_inner, d_state)``.
        b: Additive inputs of shape ``(batch, length, d_inner, d_state)``.

    Returns:
        Hidden states ``h`` of shape ``(batch, length, d_inner, d_state)``.
    """
    length = a.shape[1]
    if length <= 1:
        return b

    step = 1
    while step < length:
        a_prev = a[:, :-step]
        b_prev = b[:, :-step]
        a_curr = a[:, step:]
        b_curr = b[:, step:]

        new_a = a_curr * a_prev
        new_b = a_curr * b_prev + b_curr

        a = torch.cat([a[:, :step], new_a], dim=1)
        b = torch.cat([b[:, :step], new_b], dim=1)
        step *= 2

    return b


def selective_scan_parallel_torch(
    x: Tensor,
    delta: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor | None = None,
    initial_state: Tensor | None = None,
    return_final_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Compute the selective state space scan using a log-depth parallel scan.

    Matches :func:`streammind.ops.scan_reference.selective_scan_ref` in outputs
    and gradients while avoiding the O(L) Python loop.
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
    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    if length == 0:
        y = torch.empty((batch, 0, d_inner), device=x.device, dtype=out_dtype)
        if return_final_state:
            final_h = (
                initial_state.to(acc_dtype).clone()
                if initial_state is not None
                else torch.zeros((batch, d_inner, d_state), device=x.device, dtype=acc_dtype)
            )
            return y, final_h
        return y

    x_f = x.to(acc_dtype)
    delta_f = delta.to(acc_dtype)
    A_f = A.to(acc_dtype)
    B_f = B.to(acc_dtype)
    C_f = C.to(acc_dtype)

    delta_A = torch.exp(delta_f.unsqueeze(-1) * A_f)
    delta_B_x = (delta_f * x_f).unsqueeze(-1) * B_f.unsqueeze(2)

    if initial_state is not None:
        init_a = torch.ones((batch, 1, d_inner, d_state), device=x.device, dtype=acc_dtype)
        init_b = initial_state.to(acc_dtype).unsqueeze(1)
        h_all = _associative_scan_log_depth(
            torch.cat([init_a, delta_A], dim=1),
            torch.cat([init_b, delta_B_x], dim=1),
        )
        h = h_all[:, 1:]
    else:
        h = _associative_scan_log_depth(delta_A, delta_B_x)

    y = (h * C_f.unsqueeze(2)).sum(dim=-1)
    if D is not None:
        y = y + x_f * D.to(acc_dtype)

    y = y.to(out_dtype)
    if return_final_state:
        return y, h[:, -1]
    return y
