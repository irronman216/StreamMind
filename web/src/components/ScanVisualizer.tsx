"use client";

import { useState } from "react";
import { motion } from "framer-motion";

const TOKENS = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"];

export function ScanVisualizer() {
  const [mode, setMode] = useState<"parallel" | "sequential">("parallel");
  const [step, setStep] = useState<number>(1);

  const maxStep = mode === "parallel" ? 3 : 7;
  const activePairs =
    mode === "parallel"
      ? Array.from({ length: 8 }, (_, idx) => {
          const stride = 1 << (step - 1);
          return idx >= stride ? [idx - stride, idx] : null;
        }).filter((pair): pair is [number, number] => pair !== null)
      : [[step - 1, step]];

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
        <div>
          <h3 className="text-lg font-semibold text-white">Parallel Associative Scan Visualizer</h3>
          <p className="text-sm text-slate-400">
            Combine operator:{" "}
            <code className="rounded bg-slate-800 px-2 py-0.5 text-cyan-300">
              (a1, b1) o (a2, b2) = (a1*a2, a2*b1 + b2)
            </code>
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setMode("parallel");
              setStep(1);
            }}
            className={`rounded-lg px-3 py-1.5 text-sm font-medium transition ${
              mode === "parallel"
                ? "bg-cyan-500 text-slate-950"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
          >
            Parallel Tree (O(log L) = 3 steps)
          </button>
          <button
            type="button"
            onClick={() => {
              setMode("sequential");
              setStep(1);
            }}
            className={`rounded-lg px-3 py-1.5 text-sm font-medium transition ${
              mode === "sequential"
                ? "bg-amber-400 text-slate-950"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
          >
            Sequential (O(L) = 7 steps)
          </button>
        </div>
      </div>

      <div className="mb-6 flex items-center gap-4">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          Step {step} / {maxStep}
        </span>
        <input
          type="range"
          min={1}
          max={maxStep}
          value={step}
          onChange={(e) => setStep(Number(e.target.value))}
          className="h-2 flex-1 cursor-pointer accent-cyan-400"
        />
      </div>

      <div className="grid grid-cols-4 gap-3 sm:grid-cols-8">
        {TOKENS.map((tok, idx) => {
          const isTarget = activePairs.some(([, dst]) => dst === idx);
          const isSource = activePairs.some(([src]) => src === idx);
          return (
            <motion.div
              key={tok}
              animate={{
                scale: isTarget ? 1.05 : 1,
                borderColor: isTarget ? "#22d3ee" : isSource ? "#fbbf24" : "#1e293b",
              }}
              transition={{ duration: 0.2 }}
              className="flex flex-col items-center rounded-xl border bg-slate-950/70 p-3 text-center"
            >
              <span className="text-xs text-slate-400">{tok}</span>
              <span className="mt-1 font-mono text-sm font-semibold text-white">h[{idx}]</span>
              <span className="mt-1 text-[11px] text-slate-400">
                {isTarget ? "updated" : isSource ? "carry" : "idle"}
              </span>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}
