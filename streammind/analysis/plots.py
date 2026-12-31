"""Summary tables and figure generation from benchmark JSON results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_benchmark_json(path: str | Path) -> dict[str, Any]:
    """Load a benchmark JSON file produced by ``bench_scan`` or ``bench_model``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def format_scan_markdown_table(payload: dict[str, Any]) -> str:
    """Format scan benchmark results as a Markdown summary table."""
    lines = [
        "| Backend | Seq Len | Batch | Fwd (ms) | Fwd+Bwd (ms) | Peak Mem (MB) |",
        "|---|---|---|---|---|---|",
    ]
    for row in payload.get("results", []):
        if row.get("oom"):
            lines.append(f"| {row['backend']} | {row['seq_len']} | {row['batch_size']} | OOM | OOM | OOM |")
        else:
            fwd_ms = f"{row['fwd']['median_ms']:.2f}"
            fb_ms = f"{row['fwd_bwd']['median_ms']:.2f}"
            mem = f"{row['fwd_bwd']['peak_memory_mb']:.1f}"
            lines.append(
                f"| {row['backend']} | {row['seq_len']} | {row['batch_size']} | {fwd_ms} | {fb_ms} | {mem} |"
            )
    return "\n".join(lines)


def plot_scan_scaling(payload: dict[str, Any], out_path: str | Path) -> Path:
    """Plot forward+backward latency vs. sequence length (requires matplotlib)."""
    import matplotlib.pyplot as plt

    by_backend: dict[str, tuple[list[int], list[float]]] = {}
    for row in payload.get("results", []):
        if row.get("oom"):
            continue
        xs, ys = by_backend.setdefault(row["backend"], ([], []))
        xs.append(row["seq_len"])
        ys.append(row["fwd_bwd"]["median_ms"])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for backend, (xs, ys) in by_backend.items():
        ax.plot(xs, ys, marker="o", label=backend)

    ax.set_xlabel("Sequence Length (tokens)")
    ax.set_ylabel("Forward + Backward Latency (ms)")
    ax.set_title("Selective Scan Scaling")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out
