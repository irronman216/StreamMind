"""Kernel-level scan benchmark across sequence lengths and implementations."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import torch

from streammind.ops import (
    HAS_TRITON,
    selective_scan_parallel_torch,
    selective_scan_ref,
    selective_scan_triton,
)


def get_env_metadata() -> dict[str, Any]:
    """Collect hardware and software versions for reproducible benchmark JSONs."""
    meta: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "triton_available": HAS_TRITON,
        "gpu_name": None,
    }
    if torch.cuda.is_available():
        meta["gpu_name"] = torch.cuda.get_device_name(0)
    if HAS_TRITON:
        import triton

        meta["triton_version"] = triton.__version__
    return meta


def _measure_fn(
    fn: Callable[[], None],
    device: torch.device,
    warmup: int = 3,
    repeats: int = 10,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    timings_ms: list[float] = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    return {
        "median_ms": statistics.median(timings_ms),
        "min_ms": min(timings_ms),
        "max_ms": max(timings_ms),
        "peak_memory_mb": peak_mem_mb,
    }


def benchmark_scan(
    lengths: list[int],
    d_inner: int = 512,
    d_state: int = 16,
    batch_size: int | None = None,
    total_tokens: int = 16384,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    backends: list[str] | None = None,
    warmup: int = 3,
    repeats: int = 10,
) -> dict[str, Any]:
    """Benchmark scan implementations across sequence lengths."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    if backends is None:
        backends = ["reference", "parallel_torch"]
        if device.type == "cuda" and HAS_TRITON:
            backends.append("triton")

    impls: dict[str, Callable[..., torch.Tensor]] = {
        "reference": selective_scan_ref,
        "parallel_torch": selective_scan_parallel_torch,
        "triton": selective_scan_triton,
    }

    records: list[dict[str, Any]] = []
    for seq_len in lengths:
        bsz = batch_size if batch_size is not None else max(1, total_tokens // seq_len)
        for name in backends:
            fn = impls[name]
            try:
                x = torch.randn(bsz, seq_len, d_inner, device=device, dtype=dtype, requires_grad=True)
                delta = (
                    torch.rand(bsz, seq_len, d_inner, device=device, dtype=dtype) * 0.1 + 0.05
                ).requires_grad_(True)
                A = (-torch.rand(d_inner, d_state, device=device, dtype=torch.float32) - 0.5).requires_grad_(
                    True
                )
                B = torch.randn(bsz, seq_len, d_state, device=device, dtype=dtype, requires_grad=True)
                C = torch.randn(bsz, seq_len, d_state, device=device, dtype=dtype, requires_grad=True)
                D = torch.ones(d_inner, device=device, dtype=torch.float32, requires_grad=True)

                def fwd() -> None:
                    with torch.no_grad():
                        fn(x, delta, A, B, C, D)

                def fwd_bwd() -> None:
                    for t in (x, delta, A, B, C, D):
                        t.grad = None
                    y = fn(x, delta, A, B, C, D)
                    y.sum().backward()

                fwd_stats = _measure_fn(fwd, device, warmup=warmup, repeats=repeats)
                fb_stats = _measure_fn(fwd_bwd, device, warmup=warmup, repeats=repeats)
                records.append(
                    {
                        "backend": name,
                        "seq_len": seq_len,
                        "batch_size": bsz,
                        "oom": False,
                        "fwd": fwd_stats,
                        "fwd_bwd": fb_stats,
                    }
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                records.append(
                    {"backend": name, "seq_len": seq_len, "batch_size": bsz, "oom": True}
                )

    return {
        "metadata": {
            **get_env_metadata(),
            "d_inner": d_inner,
            "d_state": d_state,
            "dtype": str(dtype),
        },
        "results": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark selective scan kernels.")
    parser.add_argument("--lengths", nargs="+", type=int, default=[1024, 2048, 4096, 8192])
    parser.add_argument("--d-inner", type=int, default=512)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--total-tokens", type=int, default=16384)
    parser.add_argument("--out", default="results/bench_scan.json")
    args = parser.parse_args()

    payload = benchmark_scan(
        lengths=args.lengths,
        d_inner=args.d_inner,
        d_state=args.d_state,
        batch_size=args.batch_size,
        total_tokens=args.total_tokens,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
