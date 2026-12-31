"""Full-model training-step and inference decode benchmarks (Mamba vs Transformer)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from streammind.bench.bench_scan import get_env_metadata
from streammind.model import MambaConfig, MambaLM, TransformerConfig, TransformerLM
from streammind.ops import (
    HAS_TRITON,
    generate_recurrent,
    selective_scan_parallel_torch,
    selective_scan_triton,
)


def benchmark_models(
    lengths: list[int],
    mamba_cfg: MambaConfig,
    tf_cfg: TransformerConfig,
    batch_size: int = 1,
    decode_tokens: int = 16,
    device: torch.device | str | None = None,
    warmup: int = 2,
    repeats: int = 5,
) -> dict[str, Any]:
    """Benchmark MambaLM vs TransformerLM training step and decode throughput."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    scan_fn = selective_scan_triton if (device.type == "cuda" and HAS_TRITON) else selective_scan_parallel_torch
    mamba = MambaLM(mamba_cfg, scan_fn=scan_fn).to(device)
    tf_sdpa = TransformerLM(tf_cfg).to(device)

    records: list[dict[str, Any]] = []
    for seq_len in lengths:
        for name, model in [("mamba", mamba), ("transformer_sdpa", tf_sdpa)]:
            try:
                tokens = torch.randint(0, mamba_cfg.vocab_size, (batch_size, seq_len + 1), device=device)
                x, y = tokens[:, :-1], tokens[:, 1:]

                def train_step() -> None:
                    model.zero_grad(set_to_none=True)
                    _, loss = model(x, targets=y)
                    loss.backward()

                for _ in range(warmup):
                    train_step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)

                step_ms: list[float] = []
                for _ in range(repeats):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    train_step()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    step_ms.append((time.perf_counter() - t0) * 1000.0)

                peak_mem_mb = (
                    torch.cuda.max_memory_allocated(device) / (1024**2)
                    if device.type == "cuda"
                    else 0.0
                )
                median_ms = statistics.median(step_ms)
                tok_per_s = (batch_size * seq_len) / max(1e-6, median_ms / 1000.0)

                decode_tok_s = None
                if name == "mamba":
                    prompt = x[:1, : min(seq_len, 16)]
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    td0 = time.perf_counter()
                    generate_recurrent(model, prompt, max_new_tokens=decode_tokens, temperature=0.0)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    decode_tok_s = decode_tokens / max(1e-6, time.perf_counter() - td0)

                records.append(
                    {
                        "model": name,
                        "seq_len": seq_len,
                        "batch_size": batch_size,
                        "oom": False,
                        "train_step_median_ms": median_ms,
                        "train_tokens_per_sec": tok_per_s,
                        "peak_memory_mb": peak_mem_mb,
                        "decode_tokens_per_sec": decode_tok_s,
                    }
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                records.append(
                    {"model": name, "seq_len": seq_len, "batch_size": batch_size, "oom": True}
                )

    return {"metadata": get_env_metadata(), "results": records}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MambaLM vs TransformerLM.")
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 1024, 2048])
    parser.add_argument("--mamba-config", default="configs/tiny.yaml")
    parser.add_argument("--tf-config", default="configs/transformer_130m.yaml")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--out", default="results/bench_model.json")
    args = parser.parse_args()

    payload = benchmark_models(
        lengths=args.lengths,
        mamba_cfg=MambaConfig.from_yaml(args.mamba_config),
        tf_cfg=TransformerConfig.from_yaml(args.tf_config),
        batch_size=args.batch_size,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
