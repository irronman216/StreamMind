"""Unit tests for perplexity, passkey retrieval, and MQAR evaluation suites."""

from __future__ import annotations

import math

import torch

from streammind.eval import (
    evaluate_mqar,
    evaluate_passkey,
    evaluate_perplexity,
    make_mqar_batch,
    make_passkey_batch,
)
from streammind.model import MambaConfig, MambaLM, TransformerConfig, TransformerLM
from streammind.ops import selective_scan_parallel_torch


def test_evaluate_perplexity_mamba_and_transformer() -> None:
    torch.manual_seed(30)
    vocab_size = 64
    tokens = torch.randint(0, vocab_size, (100,))

    mamba = MambaLM(
        MambaConfig(d_model=32, n_layers=2, d_state=8, vocab_size=vocab_size),
        scan_fn=selective_scan_parallel_torch,
    )
    tf = TransformerLM(
        TransformerConfig(
            d_model=32,
            n_layers=2,
            n_heads=4,
            head_dim=8,
            mlp_hidden_dim=64,
            vocab_size=vocab_size,
        )
    )

    for model in (mamba, tf):
        res = evaluate_perplexity(model, tokens, lengths=[16, 32], batch_size=2)
        assert [r["length"] for r in res] == [16, 32]
        for row in res:
            assert math.isfinite(row["loss"]) and row["loss"] > 0.0
            assert math.isfinite(row["perplexity"]) and row["perplexity"] >= 1.0


def test_passkey_batch_and_eval() -> None:
    inputs, keys = make_passkey_batch(
        batch_size=8, seq_len=24, vocab_size=64, depth=0.5, marker_token=0, seed=31
    )
    assert inputs.shape == (8, 24)
    assert keys.shape == (8,)
    assert (inputs[:, -1] == 0).all()
    # Marker + key placed at int(0.5 * (24 - 3)) = 10
    assert (inputs[:, 10] == 0).all()
    assert torch.equal(inputs[:, 11], keys)

    model = MambaLM(
        MambaConfig(d_model=32, n_layers=2, d_state=8, vocab_size=64),
        scan_fn=selective_scan_parallel_torch,
    )
    res = evaluate_passkey(
        model, seq_lengths=[16, 24], vocab_size=64, depths=(0.2, 0.8), num_trials=4
    )
    assert len(res) == 4
    for row in res:
        assert 0.0 <= row["accuracy"] <= 1.0


def test_mqar_batch_and_eval() -> None:
    inputs, targets, mask = make_mqar_batch(
        batch_size=4, seq_len=24, num_kv_pairs=4, vocab_size=64, seed=32
    )
    assert inputs.shape == (4, 24)
    assert targets.shape == (4, 24)
    assert mask.shape == (4, 24)
    assert (mask.sum(dim=1) == 4).all()

    # Every queried key must map back to its exact value from the prefix.
    for b in range(4):
        kv_map = {int(inputs[b, 2 * i]): int(inputs[b, 2 * i + 1]) for i in range(4)}
        for pos in range(20, 24):
            q_key = int(inputs[b, pos])
            assert int(targets[b, pos]) == kv_map[q_key]

    model = MambaLM(
        MambaConfig(d_model=32, n_layers=2, d_state=8, vocab_size=64),
        scan_fn=selective_scan_parallel_torch,
    )
    res = evaluate_mqar(model, seq_len=24, num_kv_pairs=4, vocab_size=64, num_trials=6)
    assert res["seq_len"] == 24
    assert res["num_kv_pairs"] == 4
    assert 0.0 <= res["accuracy"] <= 1.0
