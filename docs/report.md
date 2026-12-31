# StreamMind Technical Report

## 1. Overview
StreamMind is a Mamba-style selective state space language model built from scratch with hand-written Triton GPU kernels, trained alongside a parameter-matched Llama-style FlashAttention (SDPA) transformer baseline.

## 2. Kernel Implementation & Optimization
- **Reference oracle:** `streammind/ops/scan_reference.py`
- **Parallel PyTorch scan:** `streammind/ops/scan_parallel_torch.py`
- **Triton forward & backward kernels:** `streammind/ops/scan_triton_fwd.py`, `streammind/ops/scan_triton_bwd.py`
- **Profiling & bandwidth (% of GPU peak):** *(fill after running Nsight Compute / `bench_scan.py` on A100/H100)*

## 3. Scaling Benchmarks (1K–64K+)
- **Hardware & versions:** *(state GPU model, CUDA, PyTorch, Triton versions)*
- **Training step latency & peak memory:** *(insert table from `bench_model.py`)*
- **Decode throughput & KV-cache vs. constant SSM state:** *(insert measurements)*

## 4. Language Modeling, Extrapolation & Recall
- **Perplexity vs. context length:** *(insert results from `perplexity_vs_length.py`)*
- **Where StreamMind loses (Passkey & MQAR):** *(insert exact recall accuracy and hybrid comparison)*
- **Ablations:** Selectivity (LTI vs. selective), state size `N`, `conv1d`, and hybrid attention.
