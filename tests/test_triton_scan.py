"""Tests for custom Triton forward/backward selective-scan kernels."""

from __future__ import annotations

import pytest
import torch

from streammind.ops import (
    HAS_TRITON,
    selective_scan_ref,
    selective_scan_triton,
    selective_scan_triton_fwd,
)


def test_triton_scan_raises_cleanly_when_unavailable() -> None:
    if HAS_TRITON and torch.cuda.is_available():
        pytest.skip("Triton + CUDA are available; testing fallback only on CPU/non-Triton")

    x = torch.randn(1, 4, 4)
    delta = torch.rand(1, 4, 4)
    A = -torch.ones(4, 4)
    B = torch.randn(1, 4, 4)
    C = torch.randn(1, 4, 4)

    with pytest.raises((ImportError, ValueError)):
        selective_scan_triton(x, delta, A, B, C)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Requires CUDA GPU and Triton (run in WSL2/Linux)",
)
@pytest.mark.parametrize("length", [1, 17, 64, 130])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_fwd_and_bwd_match_reference(length: int, dtype: torch.dtype) -> None:
    torch.manual_seed(40)
    device = torch.device("cuda")
    batch, d_inner, d_state = 2, 16, 16

    def make_inputs() -> tuple[torch.Tensor, ...]:
        g = torch.Generator(device="cpu").manual_seed(40)
        x = torch.randn(batch, length, d_inner, generator=g, dtype=dtype).to(device).requires_grad_(True)
        delta = (
            (torch.rand(batch, length, d_inner, generator=g, dtype=dtype) * 0.1 + 0.05)
            .to(device)
            .requires_grad_(True)
        )
        A = (-torch.rand(d_inner, d_state, generator=g, dtype=torch.float32) - 0.5).to(
            device
        ).requires_grad_(True)
        B = torch.randn(batch, length, d_state, generator=g, dtype=dtype).to(device).requires_grad_(True)
        C = torch.randn(batch, length, d_state, generator=g, dtype=dtype).to(device).requires_grad_(True)
        D = torch.randn(d_inner, generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        return x, delta, A, B, C, D

    ref_in = make_inputs()
    tri_in = make_inputs()

    y_ref = selective_scan_ref(*ref_in)
    y_tri = selective_scan_triton(*tri_in)

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(y_tri, y_ref, atol=atol, rtol=rtol)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_tri.backward(grad_out)

    for g_ref, g_tri in zip(ref_in, tri_in):
        assert g_ref.grad is not None and g_tri.grad is not None
        assert torch.allclose(g_tri.grad, g_ref.grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Requires CUDA GPU and Triton (run in WSL2/Linux)",
)
def test_triton_fwd_final_state() -> None:
    torch.manual_seed(41)
    device = torch.device("cuda")
    x = torch.randn(2, 70, 8, device=device)
    delta = torch.rand(2, 70, 8, device=device) * 0.1 + 0.05
    A = -torch.ones(8, 16, device=device)
    B = torch.randn(2, 70, 16, device=device)
    C = torch.randn(2, 70, 16, device=device)

    y_ref, h_ref = selective_scan_ref(x, delta, A, B, C, return_final_state=True)
    y_tri, h_tri = selective_scan_triton_fwd(x, delta, A, B, C, return_final_state=True)

    assert torch.allclose(y_tri, y_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(h_tri, h_ref, atol=1e-4, rtol=1e-4)
