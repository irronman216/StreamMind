"""Unit tests for the reference sequential scan, MambaBlock, and MambaLM."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from streammind.model import MambaBlock, MambaConfig, MambaLM
from streammind.ops import selective_scan_ref

ROOT_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("length", [1, 7, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selective_scan_ref_shapes_and_dtypes(length: int, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    batch, d_inner, d_state = 2, 8, 4
    x = torch.randn(batch, length, d_inner, dtype=dtype)
    delta = torch.rand(batch, length, d_inner, dtype=dtype) * 0.1 + 0.01
    A = -torch.exp(torch.randn(d_inner, d_state, dtype=torch.float32))
    B = torch.randn(batch, length, d_state, dtype=dtype)
    C = torch.randn(batch, length, d_state, dtype=dtype)
    D = torch.ones(d_inner, dtype=torch.float32)

    y, final_state = selective_scan_ref(x, delta, A, B, C, D=D, return_final_state=True)
    assert y.shape == (batch, length, d_inner)
    assert y.dtype == dtype
    assert final_state.shape == (batch, d_inner, d_state)
    assert torch.isfinite(y).all()
    assert torch.isfinite(final_state).all()


def test_selective_scan_ref_causality() -> None:
    torch.manual_seed(1)
    batch, length, d_inner, d_state = 2, 12, 6, 4
    x1 = torch.randn(batch, length, d_inner)
    x2 = x1.clone()
    x2[:, 5, :] += 3.0

    delta = torch.rand(batch, length, d_inner) * 0.1 + 0.01
    A = -torch.ones(d_inner, d_state)
    B = torch.randn(batch, length, d_state)
    C = torch.randn(batch, length, d_state)
    D = torch.ones(d_inner)

    y1 = selective_scan_ref(x1, delta, A, B, C, D=D)
    y2 = selective_scan_ref(x2, delta, A, B, C, D=D)

    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-6)
    assert not torch.allclose(y1[:, 5:, :], y2[:, 5:, :])


def test_selective_scan_ref_gradcheck() -> None:
    torch.manual_seed(2)
    batch, length, d_inner, d_state = 1, 4, 3, 2
    x = torch.randn(batch, length, d_inner, dtype=torch.float64, requires_grad=True)
    delta = (torch.rand(batch, length, d_inner, dtype=torch.float64) * 0.1 + 0.05).requires_grad_(
        True
    )
    A = (-torch.rand(d_inner, d_state, dtype=torch.float64) - 0.5).requires_grad_(True)
    B = torch.randn(batch, length, d_state, dtype=torch.float64, requires_grad=True)
    C = torch.randn(batch, length, d_state, dtype=torch.float64, requires_grad=True)
    D = torch.randn(d_inner, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        selective_scan_ref, (x, delta, A, B, C, D), eps=1e-6, atol=1e-4, rtol=1e-3
    )


def test_mamba_block_causality_and_shape() -> None:
    torch.manual_seed(3)
    block = MambaBlock(d_model=32, d_state=8, expand=2, d_conv=4)
    x1 = torch.randn(2, 10, 32)
    x2 = x1.clone()
    x2[:, 6, :] += 5.0

    y1 = block(x1)
    y2 = block(x2)

    assert y1.shape == x1.shape
    assert torch.isfinite(y1).all()
    assert torch.allclose(y1[:, :6, :], y2[:, :6, :], atol=1e-6)
    assert not torch.allclose(y1[:, 6:, :], y2[:, 6:, :])


def test_mamba_lm_configs_and_param_counts() -> None:
    tiny_cfg = MambaConfig.from_yaml(ROOT_DIR / "configs" / "tiny.yaml")
    tiny_model = MambaLM(tiny_cfg)
    tiny_params = tiny_model.num_parameters()
    # ~10-20M params per brief
    assert 10_000_000 <= tiny_params <= 20_000_000
    assert tiny_model.lm_head.weight is tiny_model.embedding.weight

    base_cfg = MambaConfig.from_yaml(ROOT_DIR / "configs" / "base_130m.yaml")
    base_model = MambaLM(base_cfg)
    base_params = base_model.num_parameters()
    # ~130M params per brief
    assert 120_000_000 <= base_params <= 145_000_000


def test_mamba_lm_sanity_training_step() -> None:
    torch.manual_seed(4)
    cfg = MambaConfig(d_model=32, n_layers=2, d_state=8, vocab_size=128)
    model = MambaLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    tokens = torch.randint(0, cfg.vocab_size, (2, 17))
    x = tokens[:, :-1]
    y = tokens[:, 1:]

    losses: list[float] = []
    for _ in range(5):
        optimizer.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert all(torch.isfinite(torch.tensor(v)) for v in losses)
    assert losses[-1] < losses[0]
