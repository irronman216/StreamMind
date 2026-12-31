import benchmarks from "@/data/benchmarks.json";
import { RecallTrainingLab } from "@/components/RecallTrainingLab";
import { ScalingExplorer } from "@/components/ScalingExplorer";
import { ScanVisualizer } from "@/components/ScanVisualizer";

export default function HomePage() {
  return (
    <main className="mx-auto max-w-6xl px-6 py-12 space-y-16">
      {/* Header / Hero */}
      <header className="space-y-6">
        <div className="inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300">
          Mamba-Style Selective SSM • Hand-Written Triton Kernels
        </div>
        <h1 className="text-4xl font-bold tracking-tight text-white sm:text-5xl">
          StreamMind
        </h1>
        <p className="max-w-3xl text-lg text-slate-300">
          A language model whose cost grows linearly with context length, built from scratch with
          hand-written Triton forward/backward parallel-scan kernels, trained alongside a
          parameter-matched FlashAttention transformer baseline, and analyzed honestly—including
          where it loses.
        </p>

        <div className="flex flex-wrap gap-3 text-sm">
          <a
            href="https://github.com/irronman216/StreamMind"
            target="_blank"
            rel="noreferrer"
            className="rounded-lg bg-white px-4 py-2 font-medium text-slate-950 hover:bg-slate-200 transition"
          >
            GitHub Repository
          </a>
          <a
            href="#scaling"
            className="rounded-lg border border-slate-700 px-4 py-2 font-medium text-slate-200 hover:bg-slate-800 transition"
          >
            Scaling Explorer
          </a>
          <a
            href="#visualizer"
            className="rounded-lg border border-slate-700 px-4 py-2 font-medium text-slate-200 hover:bg-slate-800 transition"
          >
            Scan Visualizer
          </a>
        </div>

        {benchmarks.isPreviewData && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
            <strong>Preview Data:</strong> {benchmarks.hardwareNote}
          </div>
        )}
      </header>

      {/* Scaling Explorer */}
      <section id="scaling" className="scroll-mt-8">
        <ScalingExplorer data={benchmarks.scaling} />
      </section>

      {/* Scan Visualizer */}
      <section id="visualizer" className="scroll-mt-8">
        <ScanVisualizer />
      </section>

      {/* Kernel Anatomy */}
      <section id="anatomy" className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
        <h3 className="text-lg font-semibold text-white">Kernel Anatomy (HBM vs. SRAM)</h3>
        <p className="mt-1 text-sm text-slate-400">
          Why the fused Triton kernel beats naive PyTorch: avoiding the O(B * L * D * N) HBM
          materialization.
        </p>
        <div className="mt-6 grid gap-4 md:grid-cols-3">
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
            <div className="text-xs font-semibold uppercase tracking-wider text-rose-400">
              1. Load Once (HBM → SRAM)
            </div>
            <p className="mt-2 text-sm text-slate-300">
              Each Triton program handles one <code>(batch, d_inner)</code> slice, streaming{" "}
              <code>x, Δ, B, C</code> in chunks of <code>BLOCK_L</code> into on-chip SRAM.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
            <div className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
              2. Scan in Registers
            </div>
            <p className="mt-2 text-sm text-slate-300">
              <code>tl.associative_scan</code> computes intra-chunk states in <code>fp32</code>,
              carrying the <code>(d_state,)</code> hidden state in registers across chunks.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
            <div className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
              3. Recompute Backward
            </div>
            <p className="mt-2 text-sm text-slate-300">
              Backward pass recomputes states on-chip during a reverse scan, trading minimal
              compute for massive HBM memory savings.
            </p>
          </div>
        </div>
      </section>

      {/* Recall & Training Lab */}
      <section id="labs" className="scroll-mt-8">
        <RecallTrainingLab
          recall={benchmarks.recall}
          trainingCurves={benchmarks.trainingCurves}
        />
      </section>

      {/* Reproduce */}
      <section id="reproduce" className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
        <h3 className="text-lg font-semibold text-white">Reproduce Locally or on Cloud GPU</h3>
        <pre className="mt-4 overflow-x-auto rounded-xl bg-slate-950 p-4 text-xs text-slate-300">
          <code>{`pip install -e ".[dev,train,eval]"
pytest -v
python -m streammind.bench.bench_scan --lengths 1024 2048 4096 8192 16384 32768 65536
python -m streammind.bench.bench_model --lengths 1024 2048 4096 8192 16384`}</code>
        </pre>
      </section>
    </main>
  );
}
