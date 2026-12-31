"""Triton backward kernel and autograd Function for selective state space scan.

Recomputes forward states in-kernel (or per chunk) and runs a reverse scan
to compute gradients w.r.t. x, delta, A, B, C, and D without materializing
the (B, L, D, N) hidden-state tensor in HBM.
"""

from __future__ import annotations

import torch
from torch import Tensor

from streammind.ops.scan_triton_fwd import HAS_TRITON, selective_scan_triton_fwd

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _selective_scan_bwd_kernel(
        x_ptr,
        delta_ptr,
        A_ptr,
        B_ptr,
        C_ptr,
        D_ptr,
        dy_ptr,
        dx_ptr,
        ddelta_ptr,
        dA_ptr,
        dB_ptr,
        dC_ptr,
        dD_ptr,
        stride_x_b,
        stride_x_l,
        stride_x_d,
        stride_bc_b,
        stride_bc_l,
        stride_bc_n,
        stride_a_d,
        stride_a_n,
        length,
        HAS_D: tl.constexpr,
        D_STATE: tl.constexpr,
    ):
        """Reverse-time scan with forward state recomputation per (batch, d_inner)."""
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)

        n_offs = tl.arange(0, D_STATE)
        a_vals = tl.load(A_ptr + pid_d * stride_a_d + n_offs * stride_a_n).to(tl.float32)
        d_val = tl.load(D_ptr + pid_d).to(tl.float32) if HAS_D else 0.0

        # Pass 1: find final hidden state h_{L-1} in registers (no HBM state tensor).
        h = tl.zeros((D_STATE,), dtype=tl.float32)
        for t in range(0, length):
            x_t = tl.load(x_ptr + pid_b * stride_x_b + t * stride_x_l + pid_d * stride_x_d).to(
                tl.float32
            )
            dt_t = tl.load(
                delta_ptr + pid_b * stride_x_b + t * stride_x_l + pid_d * stride_x_d
            ).to(tl.float32)
            B_t = tl.load(
                B_ptr + pid_b * stride_bc_b + t * stride_bc_l + n_offs * stride_bc_n
            ).to(tl.float32)
            a_t = tl.exp(dt_t * a_vals)
            h = a_t * h + (dt_t * x_t) * B_t

        # Pass 2: reverse scan from t = L - 1 down to 0, inverting h_t = a_t * h_{t-1} + b_t.
        dh_next = tl.zeros((D_STATE,), dtype=tl.float32)
        dA_acc = tl.zeros((D_STATE,), dtype=tl.float32)
        dD_acc = 0.0

        for rev_t in range(0, length):
            t = length - 1 - rev_t
            x_off = pid_b * stride_x_b + t * stride_x_l + pid_d * stride_x_d
            bc_off = pid_b * stride_bc_b + t * stride_bc_l + n_offs * stride_bc_n

            x_t = tl.load(x_ptr + x_off).to(tl.float32)
            dt_t = tl.load(delta_ptr + x_off).to(tl.float32)
            dy_t = tl.load(dy_ptr + x_off).to(tl.float32)
            B_t = tl.load(B_ptr + bc_off).to(tl.float32)
            C_t = tl.load(C_ptr + bc_off).to(tl.float32)

            a_t = tl.exp(dt_t * a_vals)
            b_t = (dt_t * x_t) * B_t
            h_prev = (h - b_t) / a_t

            # dL/dh_t = C_t * dy_t + dh_next
            dh_t = C_t * dy_t + dh_next
            dC_t = h * dy_t
            tl.atomic_add(dC_ptr + bc_off, dC_t)

            # b_t = dt_t * x_t * B_t
            dx_t = tl.sum(dh_t * dt_t * B_t) + d_val * dy_t
            dB_t = dh_t * (dt_t * x_t)
            tl.atomic_add(dB_ptr + bc_off, dB_t)

            # a_t = exp(dt_t * A)
            da_t = dh_t * h_prev * a_t
            ddt_t = tl.sum(da_t * a_vals + dh_t * x_t * B_t)
            dA_acc += da_t * dt_t
            dD_acc += dy_t * x_t

            tl.store(dx_ptr + x_off, dx_t)
            tl.store(ddelta_ptr + x_off, ddt_t)

            dh_next = dh_t * a_t
            h = h_prev

        tl.atomic_add(dA_ptr + pid_d * stride_a_d + n_offs * stride_a_n, dA_acc)
        if HAS_D:
            tl.atomic_add(dD_ptr + pid_d, dD_acc)


class SelectiveScanTritonFn(torch.autograd.Function):
    """Autograd Function wiring Triton forward and backward kernels."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        delta: Tensor,
        A: Tensor,
        B: Tensor,
        C: Tensor,
        D: Tensor | None,
    ) -> Tensor:
        y = selective_scan_triton_fwd(x, delta, A, B, C, D=D, return_final_state=False)
        ctx.has_d = D is not None
        D_saved = D if D is not None else torch.empty(0, device=x.device, dtype=torch.float32)
        ctx.save_for_backward(x, delta, A, B, C, D_saved)
        return y  # type: ignore[return-value]

    @staticmethod
    def backward(ctx, dy: Tensor):  # type: ignore[override]
        if not HAS_TRITON:
            raise ImportError("Triton is not installed.")
        x, delta, A, B, C, D_saved = ctx.saved_tensors
        batch, length, d_inner = x.shape
        d_state = A.shape[1]

        x_c = x.contiguous()
        delta_c = delta.contiguous()
        A_c = A.contiguous()
        B_c = B.contiguous()
        C_c = C.contiguous()
        dy_c = dy.contiguous()

        dx = torch.empty_like(x_c)
        ddelta = torch.empty_like(delta_c)
        dA = torch.zeros_like(A_c, dtype=torch.float32)
        dB = torch.zeros_like(B_c, dtype=torch.float32)
        dC = torch.zeros_like(C_c, dtype=torch.float32)
        dD = (
            torch.zeros(d_inner, device=x.device, dtype=torch.float32)
            if ctx.has_d
            else torch.empty(0, device=x.device, dtype=torch.float32)
        )

        grid = (batch, d_inner)
        _selective_scan_bwd_kernel[grid](
            x_c,
            delta_c,
            A_c,
            B_c,
            C_c,
            D_saved,
            dy_c,
            dx,
            ddelta,
            dA,
            dB,
            dC,
            dD,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            B_c.stride(0),
            B_c.stride(1),
            B_c.stride(2),
            A_c.stride(0),
            A_c.stride(1),
            length,
            HAS_D=ctx.has_d,
            D_STATE=d_state,
        )

        return (
            dx,
            ddelta,
            dA.to(A.dtype),
            dB.to(B.dtype),
            dC.to(C.dtype),
            dD.to(D_saved.dtype) if ctx.has_d else None,
        )


def selective_scan_triton(
    x: Tensor,
    delta: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor | None = None,
) -> Tensor:
    """Differentiable selective scan backed by custom Triton forward/backward kernels."""
    if not HAS_TRITON:
        raise ImportError("Triton is not installed. Run in WSL2/Linux with Triton installed.")
    return SelectiveScanTritonFn.apply(x, delta, A, B, C, D)  # type: ignore[return-value]
