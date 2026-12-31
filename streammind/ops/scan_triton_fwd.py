"""Triton forward kernel for selective state space scan.

Processes each (batch, d_inner) sequence in chunks of size BLOCK_L,
keeping the running state (d_state,) in on-chip registers across chunks
and using ``tl.associative_scan`` within each chunk.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU / Windows without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _affine_combine(a1, b1, a2, b2):
        return a1 * a2, a2 * b1 + b2

    @triton.jit
    def _selective_scan_fwd_kernel(
        x_ptr,
        delta_ptr,
        A_ptr,
        B_ptr,
        C_ptr,
        D_ptr,
        y_ptr,
        h_out_ptr,
        stride_x_b,
        stride_x_l,
        stride_x_d,
        stride_bc_b,
        stride_bc_l,
        stride_bc_n,
        stride_a_d,
        stride_a_n,
        stride_h_b,
        stride_h_d,
        stride_h_n,
        length,
        HAS_D: tl.constexpr,
        STORE_FINAL_H: tl.constexpr,
        BLOCK_L: tl.constexpr,
        D_STATE: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)

        n_offs = tl.arange(0, D_STATE)
        a_vals = tl.load(A_ptr + pid_d * stride_a_d + n_offs * stride_a_n).to(tl.float32)
        d_val = tl.load(D_ptr + pid_d).to(tl.float32) if HAS_D else 0.0

        # Running state across chunks: (D_STATE,)
        h_carry = tl.zeros((D_STATE,), dtype=tl.float32)

        num_chunks = tl.cdiv(length, BLOCK_L)
        for chunk_idx in range(0, num_chunks):
            l_start = chunk_idx * BLOCK_L
            l_offs = l_start + tl.arange(0, BLOCK_L)
            mask_l = l_offs < length

            x_chunk = tl.load(
                x_ptr + pid_b * stride_x_b + l_offs * stride_x_l + pid_d * stride_x_d,
                mask=mask_l,
                other=0.0,
            ).to(tl.float32)
            delta_chunk = tl.load(
                delta_ptr + pid_b * stride_x_b + l_offs * stride_x_l + pid_d * stride_x_d,
                mask=mask_l,
                other=0.0,
            ).to(tl.float32)

            bc_offs = pid_b * stride_bc_b + l_offs[:, None] * stride_bc_l + n_offs[None, :] * stride_bc_n
            mask_ln = mask_l[:, None]
            B_chunk = tl.load(B_ptr + bc_offs, mask=mask_ln, other=0.0).to(tl.float32)
            C_chunk = tl.load(C_ptr + bc_offs, mask=mask_ln, other=0.0).to(tl.float32)

            delta_A = tl.exp(delta_chunk[:, None] * a_vals[None, :])
            delta_A = tl.where(mask_ln, delta_A, 1.0)
            delta_B_x = (delta_chunk * x_chunk)[:, None] * B_chunk

            a_scan, b_scan = tl.associative_scan(
                (delta_A, delta_B_x), axis=0, combine_fn=_affine_combine
            )

            # Incorporate carry state from previous chunks: h_t = a_scan_t * h_carry + b_scan_t
            h_chunk = a_scan * h_carry[None, :] + b_scan
            y_chunk = tl.sum(h_chunk * C_chunk, axis=1) + d_val * x_chunk

            tl.store(
                y_ptr + pid_b * stride_x_b + l_offs * stride_x_l + pid_d * stride_x_d,
                y_chunk,
                mask=mask_l,
            )

            # Extract last valid state in this chunk as carry for next chunk.
            last_idx = tl.minimum(BLOCK_L - 1, length - 1 - l_start)
            is_last = tl.arange(0, BLOCK_L) == last_idx
            h_carry = tl.sum(tl.where(is_last[:, None], h_chunk, 0.0), axis=0)

        if STORE_FINAL_H:
            tl.store(
                h_out_ptr + pid_b * stride_h_b + pid_d * stride_h_d + n_offs * stride_h_n,
                h_carry,
            )


def selective_scan_triton_fwd(
    x: Tensor,
    delta: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor | None = None,
    block_l: int = 64,
    return_final_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run the fused Triton forward selective-scan kernel."""
    if not HAS_TRITON:
        raise ImportError("Triton is not installed. Run in WSL2/Linux with Triton installed.")
    if not x.is_cuda:
        raise ValueError("selective_scan_triton_fwd requires CUDA tensors.")

    batch, length, d_inner = x.shape
    d_state = A.shape[1]
    if d_state & (d_state - 1) != 0:
        raise ValueError(f"d_state must be a power of 2 for Triton kernel, got {d_state}")

    x_c = x.contiguous()
    delta_c = delta.contiguous()
    A_c = A.contiguous()
    B_c = B.contiguous()
    C_c = C.contiguous()
    D_c = D.contiguous() if D is not None else torch.empty(0, device=x.device, dtype=torch.float32)

    y = torch.empty_like(x_c)
    final_h = torch.empty((batch, d_inner, d_state), device=x.device, dtype=torch.float32)

    grid = (batch, d_inner)
    _selective_scan_fwd_kernel[grid](
        x_c,
        delta_c,
        A_c,
        B_c,
        C_c,
        D_c,
        y,
        final_h,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        B_c.stride(0),
        B_c.stride(1),
        B_c.stride(2),
        A_c.stride(0),
        A_c.stride(1),
        final_h.stride(0),
        final_h.stride(1),
        final_h.stride(2),
        length,
        HAS_D=(D is not None),
        STORE_FINAL_H=return_final_state,
        BLOCK_L=block_l,
        D_STATE=d_state,
    )

    if return_final_state:
        return y, final_h
    return y
