"""Unit tests for Mamba ablations, HybridLM, and fused block helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from streammind.model import HybridConfig, HybridLM, MambaBlock, MambaConfig, MambaLM
from streammind.ops import selective_scan_parallel_torch
from streammind.ops.fused_block import fused_causal_conv_silu

ROOT_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("selective", [True, False])
@pytest.mark.parametrize("use_conv", [True, False])
def test_mamba_block_ablation_modes(selective: bool, use_conv: bool) -> None:
    torch.manual_seed(50)
    block = MambaBlock(
        d_model=32,
        d_state=8,
        selective=selective,
        use_conv=use_conv,
        scan_fn=selective_scan_parallel_torch,
    )
    x1 = torch.randn(2, 10, 32, requires_grad=True)
    x2 = x1.detach().clone()
    x2[:, 6, :] += 4.0

    y1 = block(x1)
    y2 = block(x2)

    assert y1.shape == x1.shape
    assert torch.isfinite(y1).all()
    assert torch.allclose(y1[:, :6, :], y2[:, :6, :], atol=1e-5)
    y1.sum().backward()
    assert x1.grad is not None and torch.isfinite(x1.grad).all()


@pytest.mark.parametrize(
    "cfg_name",
    ["tiny_lti.yaml", "tiny_no_conv.yaml", "tiny_state4.yaml", "tiny_state32.yaml"],
)
def test_ablation_configs_load_and_build(cfg_name: str) -> None:
    cfg = MambaConfig.from_yaml(ROOT_DIR / "configs" / "ablations" / cfg_name)
    model = MambaLM(cfg, scan_fn=selective_scan_parallel_torch)
    tokens = torch.randint(0, cfg.vocab_size, (1, 8))
    logits = model(tokens)
    assert logits.shape == (1, 8, cfg.vocab_size)


def test_hybrid_lm_interleaving_causality_and_training() -> None:
    torch.manual_seed(51)
    cfg = HybridConfig(
        d_model=32,
        n_layers=6,
        attn_every=3,
        n_heads=4,
        head_dim=8,
        mlp_hidden_dim=64,
        d_state=8,
        vocab_size=64,
    )
    model = HybridLM(cfg, scan_fn=selective_scan_parallel_torch)
    assert model.layer_types == [
        "mamba",
        "mamba",
        "attention",
        "mamba",
        "mamba",
        "attention",
    ]
    assert model.num_parameters() > 0

    tokens1 = torch.randint(0, cfg.vocab_size, (2, 12))
    tokens2 = tokens1.clone()
    tokens2[:, 7] = (tokens2[:, 7] + 1) % cfg.vocab_size

    logits1 = model(tokens1)
    logits2 = model(tokens2)
    assert torch.allclose(logits1[:, :7, :], logits2[:, :7, :], atol=1e-5)
    assert not torch.allclose(logits1[:, 7:, :], logits2[:, 7:, :])

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x, y = tokens1[:, :-1], tokens1[:, 1:]
    losses = []
    for _ in range(5):
        opt.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_fused_causal_conv_silu_matches_block_conv() -> None:
    torch.manual_seed(52)
    block = MambaBlock(d_model=16, d_state=4, d_conv=4)
    x_branch = torch.randn(2, 11, block.d_inner)
    ref = torch.nn.functional.silu(
        block.conv1d(x_branch.transpose(1, 2))[:, :, :11].transpose(1, 2)
    )
    fused = fused_causal_conv_silu(x_branch, block.conv1d.weight, block.conv1d.bias)
    assert torch.allclose(fused, ref, atol=1e-6)
