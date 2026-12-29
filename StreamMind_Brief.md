# StreamMind: A Mamba-Style Sequence Model With Hand-Written GPU Kernels

> A language model whose cost grows *linearly* with context length, built from scratch, with the core GPU kernel written by hand in Triton (and optionally CUDA), then trained, benchmarked against a transformer, and honestly analyzed, including where it loses.

*(Name note: "StreamMind" is a working name. Renaming the GitHub repo later is safe.)*

---

## 1. Problem Statement

### In plain words
Transformers (the architecture behind GPT) use **attention**, where every token looks at every earlier token. Double the text length and the attention work goes up about **4x**. Long inputs such as books, codebases, or hours of audio become extremely expensive in both time and memory. At inference, a transformer also has to keep a **KV cache** that grows with every token it has seen.

**Mamba** is a newer architecture (a *selective state space model*, or SSM). It reads text one token at a time and keeps a fixed-size "memory state" instead of re-reading everything. Compute grows **linearly** with length, and the state at inference is **constant size**.

There is a catch. Training Mamba efficiently needs a special operation called a **parallel scan**. Written naively in PyTorch it is slow and memory hungry, and the whole advantage disappears. The speed comes from a **custom GPU kernel** that keeps data in fast on-chip memory and avoids round trips to slow GPU memory.

### Problem statement
> *Can we build a model that handles very long sequences cheaply, and make it genuinely fast by writing the low-level GPU code ourselves? Where does it beat a transformer, and where does it lose?*

### Research questions
1. How much faster and leaner is a hand-written fused scan kernel than a naive PyTorch implementation, and how close can it get to hardware limits (memory bandwidth)?
2. At what sequence length does the model overtake a FlashAttention transformer in time and memory, for training and for generation?
3. At equal parameters and data, how does quality (perplexity) compare with a transformer?
4. Does the model work beyond its training length (length extrapolation)?
5. Where does it fail? (Exact recall tasks such as passkey retrieval and associative recall.) Does a small attention component (a hybrid) fix it?
6. Does *selectivity* (input-dependent parameters) really matter, compared with a fixed linear time-invariant SSM?

---

## 2. Background You Need to Understand (read before building)

### The state space model

```
Continuous:   h'(t) = A h(t) + B x(t)        y(t) = C h(t)

Discretized:  h_t = Abar_t * h_{t-1} + Bbar_t * x_t
              y_t = C_t * h_t + D * x_t
```

- `A` is **diagonal** (one decay rate per state dimension), `A = -exp(A_log)` so it is always negative (stable).
- `Delta_t` (step size) is produced from the input through a linear layer plus softplus.
- `Abar_t = exp(Delta_t * A)`, and `Bbar_t ~ Delta_t * B_t` (the Euler-style simplification Mamba uses).
- **Selectivity** is the key idea: `Delta_t`, `B_t`, `C_t` depend on the current input, so the model can decide what to remember and what to forget. The price is that the operation is no longer a fixed convolution, so the fast FFT trick used by older SSMs (S4) no longer applies. That is exactly why a **scan** is needed.

### Why a scan can be parallelized
Each step is a simple affine update `h -> a*h + b`. Two consecutive steps compose associatively:

```
(a1, b1) then (a2, b2)  =  (a1*a2,  a2*b1 + b2)
```

Because the combine operator is **associative**, the sequence can be split into chunks, scanned independently, and stitched together (Blelloch / Hillis-Steele style), giving log-depth parallelism instead of a strictly sequential loop.

### Why the kernel matters (hardware-aware design)
- The naive version materializes a huge tensor of hidden states `(batch, length, channels, state)` in slow GPU memory (HBM). The scan is **memory-bound**, not compute-bound.
- The fused kernel loads inputs once, keeps the running state in fast on-chip memory (SRAM / registers), and writes only the final outputs.
- In the backward pass it **recomputes** states instead of storing them, trading a little compute for a lot of memory.

### Mamba block (what you implement)

```
input x  (B, L, d_model)
 -> RMSNorm
 -> in_proj: d_model -> 2 * d_inner        (d_inner = expand * d_model, expand = 2)
 -> split into  x_branch  and  z_branch (gate)
 -> causal depthwise Conv1d (kernel 4) on x_branch -> SiLU
 -> x_proj -> (Delta_raw, B, C);  dt_proj + softplus -> Delta
 -> selective scan(x, Delta, A, B, C, D)            <-- YOUR KERNEL
 -> multiply by SiLU(z_branch)
 -> out_proj: d_inner -> d_model
 -> residual add
```

Full model: token embedding -> N stacked blocks -> final RMSNorm -> LM head (tied with embeddings).

---

## 3. Deliverables

| # | Deliverable | Description |
|---|---|---|
| 1 | **Reference Mamba** | Clean, readable PyTorch implementation with a simple sequential scan, used as the correctness oracle |
| 2 | **Parallel scan in PyTorch** | Pure PyTorch log-depth / chunked scan (fast enough to train small models, slow vs. kernels) |
| 3 | **Triton selective-scan kernel** | Fused forward **and backward** kernel, verified against the reference with gradient checks |
| 4 | **Optimized kernels** | Fusion (conv + activation + gating), tuned block sizes, profiling-driven improvements |
| 5 | **Recurrent inference mode** | Single-step update with constant-size state for fast generation |
| 6 | **Transformer baseline** | Llama-style transformer with matched parameters and identical data and training recipe |
| 7 | **Trained models** | Small (debug) and ~100-150M parameter StreamMind plus the baseline, published on Hugging Face |
| 8 | **Benchmark suite** | Reproducible time / memory / throughput benchmarks from 1K to 64K+ tokens |
| 9 | **Evaluation suite** | Perplexity vs. length, passkey retrieval, associative recall, downstream zero-shot tasks |
| 10 | **Ablations** | Selectivity, state size, hybrid attention, and others (section 7) |
| 11 | **Website** | Interactive benchmark explorer plus a visual explainer of the parallel scan |
| 12 | **Technical report + blog post** | Honest writeup including where it loses |

**Stretch deliverables:** a CUDA C++ version of the kernel; a Mamba-2 style (state space duality, chunked matmul) implementation that uses tensor cores; a hybrid model with a few attention layers; int8 state quantization.

---

## 4. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11/3.12 | Standard |
| Framework | **PyTorch 2.x** | Autograd, custom ops, ecosystem |
| Kernel language (main) | **Triton** | Python-like GPU programming; fast to iterate; has built-in associative scan primitives |
| Kernel language (stretch) | **CUDA C++** via `torch.utils.cpp_extension` | Lets you compare against Triton and learn warp shuffles and shared memory |
| Op registration | `torch.autograd.Function` (and `torch.library.custom_op`) | Wire kernel forward/backward into autograd and `torch.compile` |
| Tensor utilities | `einops` | Readable reshaping |
| Testing | `pytest`, `hypothesis` (random shapes) , `torch.autograd.gradcheck` in fp64 | Kernels fail silently; tests are not optional |
| Profiling | **Nsight Systems / Nsight Compute**, `torch.profiler`, `triton.testing.do_bench` | Find memory-bound vs compute-bound bottlenecks; measure % of peak bandwidth |
| Data | Hugging Face `datasets`, `tokenizers` | Streaming large corpora |
| Corpora | **TinyStories** / WikiText-103 (debug), **FineWeb-Edu** or SlimPajama subset (main) | Small-to-medium scale, freely available |
| Tokenizer | Reuse an existing one (GPT-NeoX or GPT-2 BPE) | Tokenizer training is out of scope here |
| Training | Plain PyTorch loop, bf16 autocast, gradient clipping, cosine LR, checkpoint/resume; optional `torch.compile` | Full control, easy to debug |
| Baseline model | Llama-style transformer (RoPE, RMSNorm, SwiGLU) using `scaled_dot_product_attention` (FlashAttention backend where supported) | A *strong* baseline makes the comparison honest |
| Evaluation | `lm-evaluation-harness` + custom passkey / MQAR scripts | Standard tasks plus targeted recall tests |
| Tracking | **Weights & Biases** (public report) | Training curves recruiters can open |
| Reference for comparison | Official `mamba-ssm` kernels (benchmark target only, not a dependency of your model) | Shows honestly how close you get to the state of the art |
| Frontend | **Next.js + TypeScript + Tailwind + Recharts**, Framer Motion | Your existing stack |
| Hosting | **Vercel** (site, static JSON data), **Hugging Face Hub** (models) | Free tiers |
| CI | GitHub Actions for CPU tests and lint (`ruff`); GPU tests run manually | GitHub runners have no GPU |

### Compute plan (be realistic)

- **Local laptop GPU (8 GB):** fine for writing and debugging kernels, small models, and short-sequence tests. Note that this GPU is a very new architecture (Blackwell), so you need a **recent PyTorch build (CUDA 12.8+) and a recent Triton**. Check version compatibility first.
- **Windows caveat:** official Triton targets Linux. Use **WSL2 (Ubuntu)** or a Linux cloud machine for kernel work. A community `triton-windows` build exists, but WSL2 is the safer route. CUDA C++ work also needs `nvcc`.
- **Free Colab T4:** works for kernel tests. It has no native bf16 and is slow, so use it for correctness checks only.
- **Rented A100 / H100** (RunPod, Lambda, Vast, Modal): use for the **headline benchmarks, the 130M training run, and 32K-128K sequence tests**. Do all debugging on small runs first and rent only when you trust the code.
- An 8 GB GPU cannot hold a 64K-token transformer run. The out-of-memory point is itself a result, but run the headline chart on a big GPU and **state the GPU model in every chart**.

---

## 5. Model Specs

| Config | d_model | Layers | State N | Params (approx.) | Purpose |
|---|---|---|---|---|---|
| **Tiny** | 256 | 6 | 16 | ~10-20M | Debugging, fast experiments, ablations |
| **Base** | 768 | 24 | 16 | ~130M | Main trained model and benchmarks |
| **Large** (stretch) | 1024 | 48 | 16 | ~370M | Only if compute allows |

- `expand = 2`, conv kernel = 4, `dt_rank = ceil(d_model / 16)`.
- Keep the SSM parameters (`A_log`, `D`, `dt` bias) in **fp32** even when training in bf16; run the scan accumulation in fp32.
- **Baseline transformer:** same number of parameters (within a few %), same tokenizer, same data order, same optimizer settings, and same token budget.
- **Hybrid (stretch):** mostly Mamba layers plus one attention layer every 6-8 layers.

---

## 6. Kernel Development Plan (the core of the project)

Build in levels. Each level must pass the tests before you move on.

**Level 0, reference scan (PyTorch).** A plain loop over time steps. Slow but obviously correct. This is the oracle for every test.

**Level 1, parallel scan in PyTorch.** Implement the associative combine operator, with a log-depth or chunked version. Use it to train the Tiny model without custom kernels.

**Level 2, Triton forward kernel.**
- Each program handles a block of (batch, channel) and processes the sequence in **chunks**.
- Inside a chunk, use a Triton associative scan (or your own tree scan).
- Carry the state across chunks. Two common designs: (a) a separate pass that scans chunk totals and then fixes up each chunk, or (b) sequential chunk loop with the state kept in registers per program.
- Load inputs once, keep state on-chip, write outputs once.
- Handle `L` not divisible by the chunk size, padding, and dtype handling.

**Level 3, Triton backward kernel (the hardest part).**
- Gradients for `x`, `Delta`, `A`, `B`, `C`, `D`, and the gate.
- This is a **reverse scan**. **Recompute** forward states inside the kernel instead of storing them.
- Gradients w.r.t. shared parameters (such as `B`, `C`, `A`) need reductions across programs: use atomics or a second reduction kernel, and discuss determinism.
- Verify with `gradcheck` (fp64 on a reference) and compare against autograd of the reference implementation.

**Level 4, fusion and tuning.**
- Fuse the causal conv1d, SiLU, and gating with the scan where practical.
- Autotune block/chunk sizes and `num_warps`.
- Profile with Nsight: check occupancy, achieved memory bandwidth, and where time goes.
- Report **achieved bandwidth as a percentage of the GPU's peak**. This is the honest measure of kernel quality, since the scan is memory-bound.

**Level 5, inference kernel.** A single-step recurrent update: `state = Abar * state + Bbar * x; y = C * state + D * x`, with the state kept between calls. Benchmark tokens per second for generation.

**Stretch levels.**
- CUDA C++ implementation (shared memory, warp shuffles) compared against your Triton version.
- **Mamba-2 / SSD** formulation: rewrite the recurrence as chunked matrix multiplications to use tensor cores.
- Mixed precision or fp8 experiments, if hardware supports it.

### Correctness testing checklist
- [ ] Forward matches the reference across random shapes, dtypes (fp32, bf16), and sequence lengths (including 1, odd lengths, non-multiples of the chunk size).
- [ ] Backward matches the reference gradients (fp64 `gradcheck`, plus fp32/bf16 relative-error tolerances).
- [ ] No NaNs or infs on long sequences and extreme `Delta` values.
- [ ] Causality test: changing token `t` never changes outputs before `t`.
- [ ] Recurrent (step) mode gives the same output as the parallel mode token for token.
- [ ] Results are reproducible, and any non-determinism (atomics) is documented.

---

## 7. Training, Evaluation and Experiments

### Training

| Stage | Model | Data | Goal |
|---|---|---|---|
| Sanity | Tiny | TinyStories / WikiText | Loss falls, matches transformer baseline trend |
| Main | Base (~130M), plus matched transformer | FineWeb-Edu or SlimPajama subset, a few billion tokens if compute allows | Quality comparison at equal parameters and data |
| Long-context (optional) | Base | Longer sequences (for example 8K-16K) | Check stability and extrapolation |

- Optimizer: AdamW, warmup plus cosine decay, weight decay, gradient clipping. Start from GPT-style hyperparameters and run a **small learning-rate sweep on the Tiny model** first (SSMs often tolerate different learning rates than transformers).
- bf16 on A100/H100 (not T4), gradient accumulation, resumable checkpoints, fixed seeds.
- Measure training throughput (tokens/sec) before committing to a long run, and budget accordingly. Report total GPU hours and cost.
- Log loss, gradient norm, throughput, and memory to W&B.

### Evaluation

| Test | What it shows |
|---|---|
| **Perplexity vs. context length** (train at 2K, evaluate at 2K-64K) | Length extrapolation: a transformer with RoPE usually degrades past its training length; SSMs often do not |
| **Passkey retrieval** (hide a number in long text, ask for it) | Exact long-range recall, where SSMs are expected to be weaker |
| **MQAR / associative recall** (synthetic key-value recall) | Mechanistic weakness test, swept across state size |
| **Selective copying** (synthetic) | Shows what selectivity buys over a non-selective SSM |
| **Zero-shot benchmarks** (HellaSwag, PIQA, ARC-Easy, LAMBADA, WinoGrande) via `lm-evaluation-harness` | General quality; a 130M model scores modestly, so report alongside the baseline and public small models |
| **Generation quality** samples | Qualitative sanity check |

### Ablations (one change at a time, Tiny model, 2-3 seeds)

- [ ] **Selective vs. fixed (LTI) SSM:** freeze `Delta`, `B`, `C` to constants. Expected: recall tasks collapse.
- [ ] **State size N:** 4, 8, 16, 32, vs. recall accuracy and speed.
- [ ] **Expansion factor** and **with / without the conv1d**.
- [ ] **Hybrid:** add attention layers and measure recall improvement vs. speed cost.
- [ ] **Kernel-level:** chunk size, fusion on/off, fp32 vs. bf16 accumulation (speed vs. numerical error).
- [ ] **Mamba-1 style vs. Mamba-2 / SSD style** (stretch).

---

## 8. Benchmark Plan (the "money chart")

### Sequence lengths
1K, 2K, 4K, 8K, 16K, 32K, 64K (and 128K if memory allows).

### Implementations compared

| Label | What it is |
|---|---|
| Naive PyTorch scan | Sequential loop (or simple materialized scan) |
| PyTorch parallel scan | Your Level 1 |
| **StreamMind Triton kernel** | Your fused kernel (forward and backward) |
| StreamMind CUDA (stretch) | Your CUDA version |
| Official `mamba-ssm` | Reference point only; report honestly how you compare |
| Transformer, vanilla attention | Quadratic memory, OOMs early |
| Transformer, FlashAttention (SDPA) | The strong baseline |

### Metrics
1. **Forward latency** and **forward + backward time** (a full training step).
2. **Peak GPU memory.**
3. **Training throughput** (tokens/sec).
4. **Inference:** prefill time, **decode tokens/sec**, and total memory including the transformer's KV cache, at each context length.
5. **Kernel efficiency:** achieved memory bandwidth as % of GPU peak.
6. **Kernel speedup:** your kernel vs. naive PyTorch (x-times faster, x-times less memory).

### Method rules (so the benchmark is credible)
- Warm up, call `torch.cuda.synchronize()`, and use `triton.testing.do_bench`; report **median and spread** over many runs.
- Keep the **total tokens per batch fixed** (for example batch x length = 64K tokens) for fair comparison, and also report batch = 1.
- Same dtype, same GPU, same model size for both architectures.
- Mark **out-of-memory** points explicitly on the chart.
- Include the GPU name, driver, CUDA, PyTorch, and Triton versions in the results file.

### Expected shape (a hypothesis, not a promise)
FlashAttention is extremely optimized, so at short lengths (around 1K-2K) the transformer will likely match or beat StreamMind. The advantage should appear as length grows, especially in **memory** and in **decode speed**, since the transformer's KV cache grows while the SSM state stays constant. If your results differ, report what you actually measured.

---

## 9. Repository Structure

```
streammind/
├── README.md
├── LICENSE
├── pyproject.toml
├── configs/
│   ├── tiny.yaml
│   ├── base_130m.yaml
│   ├── transformer_130m.yaml
│   └── ablations/
├── streammind/
│   ├── model/
│   │   ├── mamba_block.py
│   │   ├── mamba_lm.py
│   │   ├── hybrid.py                 # stretch
│   │   └── transformer_baseline.py
│   ├── ops/
│   │   ├── scan_reference.py         # Level 0
│   │   ├── scan_parallel_torch.py    # Level 1
│   │   ├── scan_triton_fwd.py        # Level 2
│   │   ├── scan_triton_bwd.py        # Level 3
│   │   ├── fused_block.py            # Level 4
│   │   ├── step_inference.py         # Level 5
│   │   └── cuda/                     # stretch: .cu + bindings
│   ├── train/
│   │   ├── train.py
│   │   └── data.py
│   ├── eval/
│   │   ├── perplexity_vs_length.py
│   │   ├── passkey.py
│   │   ├── mqar.py
│   │   └── harness_runner.py
│   ├── bench/
│   │   ├── bench_scan.py             # kernel-only
│   │   ├── bench_model.py            # full model train/decode
│   │   └── profile_notes.md
│   └── analysis/
│       └── plots.py
├── tests/                             # equivalence, gradcheck, causality, step-vs-parallel
├── scripts/                           # launch, export results, push to HF
├── results/                           # JSON/CSV with hardware and version info
├── web/                               # Next.js site
└── docs/
    ├── report.md
    └── figures/
```

---

## 10. Build Phases (in order; each ends with a verifiable checkpoint)

### Phase 0: Setup and study
- [ ] Environment on WSL2/Linux; confirm PyTorch + Triton run on your GPU.
- [ ] Read the Mamba paper, the Mamba-2 paper, and the FlashAttention paper; work through the Triton tutorials (vector add, softmax, matmul, fused attention).
- [ ] Study a minimal open-source Mamba implementation to compare against later (not to copy).
- **Done when:** you can explain the scan, the selective mechanism, and why the kernel is memory-bound.

### Phase 1: Reference model
- [ ] Mamba block and LM in plain PyTorch with the sequential scan.
- [ ] Unit tests: shapes, causality, parameter counts.
- **Done when:** a Tiny model trains and loss decreases on TinyStories.

### Phase 2: Baseline and sanity training
- [ ] Transformer baseline with matched parameters.
- [ ] Train both Tiny models on the same data; compare loss curves.
- **Done when:** both learn sensibly and the comparison pipeline is reproducible.

### Phase 3: Parallel scan in PyTorch
- [ ] Associative combine operator, chunked/log-depth scan.
- [ ] Equivalence tests against the reference.
- **Done when:** outputs and gradients match, and training is faster than the sequential loop.

### Phase 4: Triton forward kernel
- [ ] Chunked scan with on-chip state; handle arbitrary lengths.
- [ ] Equivalence tests across shapes and dtypes; first benchmark.
- **Done when:** forward matches the reference and is clearly faster than Phase 3.

### Phase 5: Triton backward kernel
- [ ] Reverse scan with recomputation; parameter-gradient reductions.
- [ ] Gradcheck and comparison with reference autograd.
- **Done when:** a Tiny model trains end to end with your kernel and the loss curve matches the reference model.

### Phase 6: Optimize and profile
- [ ] Fusion, autotuning, Nsight profiling.
- [ ] Report achieved bandwidth vs. peak, and a written bottleneck analysis.
- **Done when:** you can show each optimization's measured effect.

### Phase 7: Inference mode
- [ ] Recurrent step function; step-vs-parallel equality test.
- [ ] Generation benchmark vs. the transformer with a KV cache.

### Phase 8: Main training (rented GPU)
- [ ] Measure throughput first; then train Base and the matched transformer with identical recipes.
- [ ] Checkpoints, resume, W&B logging.

### Phase 9: Evaluation and ablations
- [ ] Perplexity vs. length, passkey, MQAR, selective copying, zero-shot tasks.
- [ ] Ablations from section 7.

### Phase 10: Benchmarks
- [ ] Full benchmark suite on A100/H100 across 1K-64K (+128K if possible).
- [ ] Export JSON for the website.

### Phase 11: Stretch (pick what fits)
- [ ] CUDA C++ kernel and comparison.
- [ ] Mamba-2 / SSD chunked-matmul version.
- [ ] Hybrid model; long-context fine-tuning.

### Phase 12: Website and release
See sections 11 and 13.

---

## 11. Website

| Page | Content |
|---|---|
| **Home** | Problem in one paragraph, headline chart, links to GitHub / Hugging Face / report |
| **Scaling Explorer** | A slider from 1K to 64K tokens showing time and memory for each implementation (precomputed benchmark JSON), with OOM markers |
| **Scan Visualizer** | Animated explanation of the parallel scan: sequential vs. tree, with the combine operator highlighted |
| **Kernel Anatomy** | Diagram of where data lives (HBM vs. SRAM), what the fused kernel loads and stores, and the speedup from each optimization |
| **Recall Lab** | Passkey and MQAR results across lengths and state sizes, showing where it fails and how the hybrid helps |
| **Training Lab** | Loss curves, throughput, and ablation comparisons |
| **Reproduce** | Commands, hardware, versions, cost |

All charts run from static JSON, so hosting costs nothing. Include an optional small generation demo only if you can host it cheaply.

---

## 12. Risks and Mitigations

| Risk | Symptom | Mitigation |
|---|---|---|
| Backward kernel bugs | Gradients slightly wrong, training quietly worse | fp64 gradcheck, compare full training curves against the reference model |
| Numerical instability | NaNs on long sequences, drift in bf16 | fp32 accumulation, keep `A`/`Delta` parameters in fp32, clamp, chunked scan |
| Kernel slower than expected | Barely beats PyTorch | Profile first; the scan is memory-bound, so reduce memory traffic and fuse before tuning compute |
| Toolchain problems | Triton/CUDA won't build on a new GPU or Windows | Use WSL2/Linux, pin versions, keep a Colab/cloud fallback |
| Compute budget | Main training too long or expensive | Measure throughput first; shrink tokens or model size; keep ablations on Tiny |
| Unfair comparison | Weak baseline makes Mamba look better | Use FlashAttention/SDPA baseline, equal params, data, and recipe |
| Overclaiming vs. official kernel | "Faster than mamba-ssm" claims | Benchmark against it and report honestly, even when you lose |
| Small-model results look weak | Near-chance on zero-shot tasks | Expected at 130M; compare only against similarly sized models |
| Non-determinism | Atomic-add gradients differ run to run | Document it, or add a deterministic reduction path |

---

## 13. Definition of Done

- [ ] Reference, parallel PyTorch, and Triton implementations all agree (forward and backward) under tests.
- [ ] Triton kernel beats naive PyTorch by a measured factor, with achieved bandwidth reported.
- [ ] Tiny and Base models trained, plus the matched transformer baseline.
- [ ] Benchmarks from 1K to 64K for time, memory, and generation speed, with OOM points shown.
- [ ] Perplexity-vs-length, passkey, and MQAR results, **including where StreamMind loses**.
- [ ] At least 4 ablations, with selectivity as one.
- [ ] Models, code, and benchmark data public; README with a one-command reproduction path.
- [ ] Website live with the Scaling Explorer and Scan Visualizer.
- [ ] Technical report or blog post.

---

## 14. How to Present It

**Tagline:** *A language model that doesn't slow down as the text gets longer, with the GPU kernel written by hand.*

**Resume bullets (fill in real numbers):**
- Implemented a Mamba-style selective state space model from scratch, with a fused Triton parallel-scan kernel (forward and backward) that runs X times faster and uses Y times less memory than a naive PyTorch implementation.
- Profiled and optimized the kernel to Z% of peak GPU memory bandwidth using Nsight Compute.
- Trained a ~130M-parameter model and a parameter-matched transformer baseline; benchmarked time and memory from 1K to 64K tokens and evaluated recall failure modes (passkey, associative recall).

**Honesty rules for the write-up:**
- Compare against a strong FlashAttention baseline, and state where the transformer wins (short contexts, exact recall).
- Report your own measurements with hardware and versions.
- Say clearly what matches the official Mamba kernels and what does not.
- Include failed attempts and what they taught you.

---

## 15. References (read first)

- Gu & Dao (2023), *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*
- Dao & Gu (2024), *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (Mamba-2)
- Gu et al. (2021), *Efficiently Modeling Long Sequences with Structured State Spaces* (S4)
- Dao et al. (2022) and Dao (2023), *FlashAttention* and *FlashAttention-2*
- Blelloch, *Prefix Sums and Their Applications* (parallel scan)
- Arora et al. (2023), *Zoology: Measuring and Improving Recall in Efficient Language Models* (MQAR)
- Lieber et al. (2024), *Jamba* (hybrid Mamba-attention models)
- Triton documentation and tutorials; the open-source `mamba-ssm` and `flash-linear-attention` repositories (as references to compare against and learn from)

*Name and scope are flexible: the repo can be renamed on GitHub at any time without breaking old links.*
