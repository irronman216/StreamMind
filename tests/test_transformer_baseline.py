"""Unit tests for the Llama-style Transformer baseline."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from streammind.model import MambaConfig, MambaLM, TransformerConfig, TransformerLM
from streammind.model.transformer_baseline import CausalSelfAttention

ROOT_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("length", [1, 7, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_transformer_lm_shapes_and_dtypes(length: int, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=4, head_dim=8, mlp_hidden_dim=64, vocab_size=128
    )
    model = TransformerLM(cfg).to(dtype)
    tokens = torch.randint(0, cfg.vocab_size, (2, length))

    logits = model(tokens)
    assert logits.shape == (2, length, cfg.vocab_size)
    assert logits.dtype == dtype
    assert torch.isfinite(logits).all()


def test_sdpa_matches_vanilla_attention() -> None:
    torch.manual_seed(1)
    attn_sdpa = CausalSelfAttention(d_model=32, n_heads=4, head_dim=8, use_sdpa=True)
    attn_vanilla = CausalSelfAttention(d_model=32, n_heads=4, head_dim=8, use_sdpa=False)
    attn_vanilla.load_state_dict(attn_sdpa.state_dict())

    x = torch.randn(2, 12, 32)
    y_sdpa = attn_sdpa(x)
    y_vanilla = attn_vanilla(x)

    assert torch.allclose(y_sdpa, y_vanilla, atol=1e-5, rtol=1e-4)


def test_transformer_lm_causality() -> None:
    torch.manual_seed(2)
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=4, head_dim=8, mlp_hidden_dim=64, vocab_size=128
    )
    model = TransformerLM(cfg)
    tokens1 = torch.randint(0, cfg.vocab_size, (2, 12))
    tokens2 = tokens1.clone()
    tokens2[:, 6] = (tokens2[:, 6] + 1) % cfg.vocab_size

    logits1 = model(tokens1)
    logits2 = model(tokens2)

    assert torch.allclose(logits1[:, :6, :], logits2[:, :6, :], atol=1e-5)
    assert not torch.allclose(logits1[:, 6:, :], logits2[:, 6:, :])


def test_transformer_130m_matches_mamba_base_param_count() -> None:
    mamba_cfg = MambaConfig.from_yaml(ROOT_DIR / "configs" / "base_130m.yaml")
    tf_cfg = TransformerConfig.from_yaml(ROOT_DIR / "configs" / "transformer_130m.yaml")

    mamba_params = MambaLM(mamba_cfg).num_parameters()
    tf_params = TransformerLM(tf_cfg).num_parameters()

    rel_diff = abs(tf_params - mamba_params) / mamba_params
    assert 120_000_000 <= tf_params <= 145_000_000
    assert rel_diff < 0.05, f"Param mismatch: mamba={mamba_params}, tf={tf_params}"


def test_transformer_lm_sanity_training_step() -> None:
    torch.manual_seed(3)
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=4, head_dim=8, mlp_hidden_dim=64, vocab_size=128
    )
    model = TransformerLM(cfg)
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
