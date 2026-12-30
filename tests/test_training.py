"""Unit tests for the shared data loader and training loop."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from streammind.model import MambaConfig, MambaLM, TransformerConfig, TransformerLM
from streammind.ops import selective_scan_parallel_torch
from streammind.train import (
    PackedTokenDataset,
    SyntheticTokenDataset,
    TrainConfig,
    cosine_lr,
    create_dataloader,
    train,
)


def test_packed_token_dataset() -> None:
    tokens = torch.arange(25)
    ds = PackedTokenDataset(tokens, seq_len=8)
    assert len(ds) == 3
    x0, y0 = ds[0]
    assert torch.equal(x0, torch.arange(0, 8))
    assert torch.equal(y0, torch.arange(1, 9))


def test_cosine_lr_schedule() -> None:
    assert cosine_lr(0, max_steps=100, warmup_steps=10, lr=1e-3, min_lr=1e-4) == pytest.approx(1e-4)
    assert cosine_lr(9, max_steps=100, warmup_steps=10, lr=1e-3, min_lr=1e-4) == pytest.approx(1e-3)
    assert cosine_lr(100, max_steps=100, warmup_steps=10, lr=1e-3, min_lr=1e-4) == pytest.approx(
        1e-4
    )


@pytest.mark.parametrize("arch", ["mamba", "transformer"])
def test_training_loop_decreases_loss_and_resumes(arch: str, tmp_path: Path) -> None:
    vocab_size = 64
    seq_len = 16
    ds = SyntheticTokenDataset(num_samples=16, seq_len=seq_len, vocab_size=vocab_size, seed=7)
    loader = create_dataloader(ds, batch_size=4, shuffle=False)

    def make_model() -> torch.nn.Module:
        torch.manual_seed(7)
        if arch == "mamba":
            return MambaLM(
                MambaConfig(d_model=32, n_layers=2, d_state=8, vocab_size=vocab_size),
                scan_fn=selective_scan_parallel_torch,
            )
        return TransformerLM(
            TransformerConfig(
                d_model=32,
                n_layers=2,
                n_heads=4,
                head_dim=8,
                mlp_hidden_dim=64,
                vocab_size=vocab_size,
            )
        )

    ckpt_dir = tmp_path / arch
    cfg1 = TrainConfig(
        arch=arch,
        seq_len=seq_len,
        batch_size=4,
        max_steps=6,
        lr=1e-2,
        min_lr=1e-3,
        warmup_steps=2,
        log_interval=0,
        save_interval=3,
        checkpoint_dir=str(ckpt_dir),
        seed=7,
    )
    res1 = train(make_model(), loader, cfg1, device=torch.device("cpu"))
    assert res1["losses"][-1] < res1["losses"][0]
    assert (ckpt_dir / "step_3.pt").exists()
    assert (ckpt_dir / "step_6.pt").exists()

    # Resume from step 3 and confirm it runs steps 4..6 cleanly.
    cfg2 = TrainConfig(
        arch=arch,
        seq_len=seq_len,
        batch_size=4,
        max_steps=6,
        lr=1e-2,
        min_lr=1e-3,
        warmup_steps=2,
        log_interval=0,
        resume_from=str(ckpt_dir / "step_3.pt"),
        seed=7,
    )
    res2 = train(make_model(), loader, cfg2, device=torch.device("cpu"))
    assert res2["steps_completed"] == 3
