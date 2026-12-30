"""Equivalence, gradient, and model-level tests for the parallel PyTorch scan."""

from __future__ import annotations

import pytest
import torch

from streammind.model import MambaConfig, MambaLM
from streammind.ops import selective_scan_parallel_torch, selective_scan_ref


@pytest.mark.parametrize("length", [0, 1, 2, 3, 7, 15, 16, 33])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_init_state", [False, True])
def test_parallel_scan_matches_reference_forward(
    length: int,
    dtype: torch.dtype,
    with_init_state: bool,
) -> None:
    torch.manual_seed(10)
    batch, d_inner, d_state = 2, 6, 4
    x = torch.randn(batch, length, d_inner, dtype=dtype)
    delta = torch.rand(batch, length, d_inner, dtype=dtype) * 0.1 + 0.01
    A = -torch.exp(torch.randn(d_inner, d_state, dtype=torch.float32))
    B = torch.randn(batch, length, d_state, dtype=dtype)
    C = torch.randn(batch, length, d_state, dtype=dtype)
    D = torch.randn(d_inner, dtype=torch.float32)
    init = (
        torch.randn(batch, d_inner, d_state, dtype=torch.float32) if with_init_state else None
    )

    y_ref, h_ref = selective_scan_ref(
        x, delta, A, B, C, D=D, initial_state=init, return_final_state=True
    )
    y_par, h_par = selective_scan_parallel_torch(
        x, delta, A, B, C, D=D, initial_state=init, return_final_state=True
    )

    atol = 1e-5 if dtype == torch.float32 else 1e-2
    rtol = 1e-4 if dtype == torch.float32 else 1e-2
    assert y_par.shape == y_ref.shape
    assert y_par.dtype == y_ref.dtype
    assert torch.allclose(y_par, y_ref, atol=atol, rtol=rtol)
    assert torch.allclose(h_par, h_ref, atol=1e-5, rtol=1e-4)


def test_parallel_scan_matches_reference_gradients() -> None:
    torch.manual_seed(11)
    batch, length, d_inner, d_state = 2, 13, 5, 4

    def make_inputs() -> tuple[torch.Tensor, ...]:
        g = torch.Generator().manual_seed(11)
        x = torch.randn(batch, length, d_inner, generator=g, requires_grad=True)
        delta = (torch.rand(batch, length, d_inner, generator=g) * 0.1 + 0.05).requires_grad_(True)
        A = (-torch.rand(d_inner, d_state, generator=g) - 0.5).requires_grad_(True)
        B = torch.randn(batch, length, d_state, generator=g, requires_grad=True)
        C = torch.randn(batch, length, d_state, generator=g, requires_grad=True)
        D = torch.randn(d_inner, generator=g, requires_grad=True)
        return x, delta, A, B, C, D

    ref_inputs = make_inputs()
    par_inputs = make_inputs()

    y_ref = selective_scan_ref(*ref_inputs)
    y_par = selective_scan_parallel_torch(*par_inputs)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_par.backward(grad_out)

    for g_ref, g_par in zip(ref_inputs, par_inputs):
        assert g_ref.grad is not None and g_par.grad is not None
        assert torch.allclose(g_par.grad, g_ref.grad, atol=1e-4, rtol=1e-4)


def test_parallel_scan_gradcheck() -> None:
    torch.manual_seed(12)
    batch, length, d_inner, d_state = 1, 5, 3, 2
    x = torch.randn(batch, length, d_inner, dtype=torch.float64, requires_grad=True)
    delta = (torch.rand(batch, length, d_inner, dtype=torch.float64) * 0.1 + 0.05).requires_grad_(
        True
    )
    A = (-torch.rand(d_inner, d_state, dtype=torch.float64) - 0.5).requires_grad_(True)
    B = torch.randn(batch, length, d_state, dtype=torch.float64, requires_grad=True)
    C = torch.randn(batch, length, d_state, dtype=torch.float64, requires_grad=True)
    D = torch.randn(d_inner, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        selective_scan_parallel_torch, (x, delta, A, B, C, D), eps=1e-6, atol=1e-4, rtol=1e-3
    )


def test_mamba_lm_parallel_matches_reference() -> None:
    torch.manual_seed(13)
    cfg = MambaConfig(d_model=32, n_layers=2, d_state=8, vocab_size=128)
    m_ref = MambaLM(cfg, scan_fn=selective_scan_ref)
    m_par = MambaLM(cfg, scan_fn=selective_scan_parallel_torch)
    m_par.load_state_dict(m_ref.state_dict())

    tokens = torch.randint(0, cfg.vocab_size, (2, 19))
    x, y = tokens[:, :-1], tokens[:, 1:]

    logits_ref, loss_ref = m_ref(x, targets=y)
    logits_par, loss_par = m_par(x, targets=y)

    assert torch.allclose(logits_par, logits_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(loss_par, loss_ref, atol=1e-5, rtol=1e-4)
