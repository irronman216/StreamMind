"""Step-vs-parallel equivalence and generation tests for recurrent inference."""

from __future__ import annotations

import pytest
import torch

from streammind.model import MambaBlock, MambaConfig, MambaLM
from streammind.ops import (
    generate_recurrent,
    init_block_state,
    init_lm_state,
    mamba_block_step,
    mamba_lm_step,
    selective_scan_parallel_torch,
    selective_scan_step,
)


@pytest.mark.parametrize("length", [1, 7, 25])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selective_scan_step_matches_parallel(length: int, dtype: torch.dtype) -> None:
    torch.manual_seed(20)
    batch, d_inner, d_state = 2, 6, 4
    x = torch.randn(batch, length, d_inner, dtype=dtype)
    delta = torch.rand(batch, length, d_inner, dtype=dtype) * 0.1 + 0.01
    A = -torch.exp(torch.randn(d_inner, d_state, dtype=torch.float32))
    B = torch.randn(batch, length, d_state, dtype=dtype)
    C = torch.randn(batch, length, d_state, dtype=dtype)
    D = torch.randn(d_inner, dtype=torch.float32)

    y_par, h_par = selective_scan_parallel_torch(x, delta, A, B, C, D=D, return_final_state=True)

    state = torch.zeros(batch, d_inner, d_state, dtype=torch.float32)
    step_outputs = []
    for t in range(length):
        y_t, state = selective_scan_step(
            x[:, t], delta[:, t], A, B[:, t], C[:, t], state, D=D
        )
        step_outputs.append(y_t)
    y_step = torch.stack(step_outputs, dim=1)

    atol = 1e-5 if dtype == torch.float32 else 1e-2
    rtol = 1e-4 if dtype == torch.float32 else 1e-2
    assert torch.allclose(y_step, y_par, atol=atol, rtol=rtol)
    assert torch.allclose(state, h_par, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("length", [1, 10, 25])
def test_mamba_block_step_matches_parallel_forward(length: int) -> None:
    torch.manual_seed(21)
    block = MambaBlock(d_model=32, d_state=8, expand=2, d_conv=4, scan_fn=selective_scan_parallel_torch)
    block.eval()

    x = torch.randn(2, length, 32)
    with torch.no_grad():
        y_par = block(x)

        state = init_block_state(block, batch_size=2, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(length):
            y_t, state = mamba_block_step(block, x[:, t], state)
            ys.append(y_t)
        y_step = torch.stack(ys, dim=1)

    assert torch.allclose(y_step, y_par, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("length", [1, 12, 20])
def test_mamba_lm_step_matches_parallel_forward(length: int) -> None:
    torch.manual_seed(22)
    cfg = MambaConfig(d_model=32, n_layers=3, d_state=8, vocab_size=128)
    model = MambaLM(cfg, scan_fn=selective_scan_parallel_torch)
    model.eval()

    tokens = torch.randint(0, cfg.vocab_size, (2, length))
    with torch.no_grad():
        logits_par = model(tokens)

        state = init_lm_state(model, batch_size=2)
        logits_list = []
        for t in range(length):
            logits_t, state = mamba_lm_step(model, tokens[:, t], state)
            logits_list.append(logits_t)
        logits_step = torch.stack(logits_list, dim=1)

    assert torch.allclose(logits_step, logits_par, atol=1e-5, rtol=1e-4)


def test_generate_recurrent_greedy_and_sampling() -> None:
    torch.manual_seed(23)
    cfg = MambaConfig(d_model=32, n_layers=2, d_state=8, vocab_size=64)
    model = MambaLM(cfg, scan_fn=selective_scan_parallel_torch)
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (2, 5))
    out1 = generate_recurrent(model, prompt, max_new_tokens=6, temperature=0.0)
    out2 = generate_recurrent(model, prompt, max_new_tokens=6, temperature=0.0)
    out_sample = generate_recurrent(model, prompt, max_new_tokens=6, temperature=0.8, top_k=10)

    assert out1.shape == (2, 11)
    assert torch.equal(out1[:, :5], prompt)
    assert torch.equal(out1, out2)
    assert out_sample.shape == (2, 11)
    assert (out_sample >= 0).all() and (out_sample < cfg.vocab_size).all()
