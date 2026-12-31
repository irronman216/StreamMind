"""Unit tests for scan/model benchmarks and analysis table formatting."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from streammind.analysis import format_scan_markdown_table, load_benchmark_json
from streammind.bench import benchmark_models, benchmark_scan
from streammind.model import MambaConfig, TransformerConfig


def test_benchmark_scan_and_markdown_table(tmp_path: Path) -> None:
    payload = benchmark_scan(
        lengths=[16, 32],
        d_inner=16,
        d_state=4,
        batch_size=2,
        device="cpu",
        backends=["reference", "parallel_torch"],
        warmup=1,
        repeats=2,
    )
    assert "metadata" in payload
    assert len(payload["results"]) == 4

    out_file = tmp_path / "bench_scan.json"
    out_file.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_benchmark_json(out_file)
    table = format_scan_markdown_table(loaded)
    assert "| reference | 16 | 2 |" in table
    assert "| parallel_torch | 32 | 2 |" in table


def test_benchmark_models_cpu() -> None:
    m_cfg = MambaConfig(d_model=32, n_layers=2, d_state=8, vocab_size=64)
    t_cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=4, head_dim=8, mlp_hidden_dim=64, vocab_size=64
    )
    payload = benchmark_models(
        lengths=[16],
        mamba_cfg=m_cfg,
        tf_cfg=t_cfg,
        batch_size=1,
        decode_tokens=4,
        device=torch.device("cpu"),
        warmup=1,
        repeats=2,
    )
    assert len(payload["results"]) == 2
    by_model = {r["model"]: r for r in payload["results"]}
    assert by_model["mamba"]["train_tokens_per_sec"] > 0
    assert by_model["mamba"]["decode_tokens_per_sec"] > 0
    assert by_model["transformer_sdpa"]["train_tokens_per_sec"] > 0
