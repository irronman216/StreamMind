# StreamMind

A Mamba-style selective state space language model built from scratch with hand-written Triton GPU kernels, trained and benchmarked against a parameter-matched FlashAttention transformer baseline.

See [StreamMind_Brief.md](StreamMind_Brief.md) for the full architecture, deliverables, and experiment plan.

## Setup

```bash
# Recommended: WSL2 (Ubuntu) or Linux with CUDA 12.8+ for Triton & Blackwell GPU support
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```
