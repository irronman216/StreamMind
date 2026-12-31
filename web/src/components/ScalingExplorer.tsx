"use client";

import { useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface ScalingRow {
  seqLen: number;
  label: string;
  mambaMs: number | null;
  tritonMs: number | null;
  tfSdpaMs: number | null;
  tfVanillaMs: number | null;
  mambaMemMb: number | null;
  tfSdpaMemMb: number | null;
  tfVanillaMemMb: number | null;
}

export function ScalingExplorer({ data }: { data: ScalingRow[] }) {
  const [maxIdx, setMaxIdx] = useState<number>(data.length - 1);
  const [metric, setMetric] = useState<"latency" | "memory">("latency");

  const visible = data.slice(0, maxIdx + 1);
  const current = data[maxIdx];

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
        <div>
          <h3 className="text-lg font-semibold text-white">Scaling Explorer (1K – 64K)</h3>
          <p className="text-sm text-slate-400">
            Selected max context:{" "}
            <span className="font-semibold text-cyan-300">{current?.label}</span>
          </p>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => setMetric("latency")}
            className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
              metric === "latency"
                ? "bg-cyan-500 text-slate-950"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
          >
            Step Latency (ms)
          </button>
          <button
            type="button"
            onClick={() => setMetric("memory")}
            className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
              metric === "memory"
                ? "bg-cyan-500 text-slate-950"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
          >
            Peak Memory (MB)
          </button>
        </div>
      </div>

      <div className="mb-6 flex items-center gap-4">
        <span className="text-xs uppercase tracking-wider text-slate-400">1K</span>
        <input
          type="range"
          min={0}
          max={data.length - 1}
          value={maxIdx}
          onChange={(e) => setMaxIdx(Number(e.target.value))}
          className="h-2 flex-1 cursor-pointer accent-cyan-400"
        />
        <span className="text-xs uppercase tracking-wider text-slate-400">64K</span>
      </div>

      <div className="h-80 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={visible} margin={{ top: 10, right: 20, left: 10, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="label" stroke="#94a3b8" />
            <YAxis stroke="#94a3b8" />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                borderColor: "#334155",
                borderRadius: "0.75rem",
              }}
            />
            <Legend />
            {metric === "latency" ? (
              <>
                <Line
                  type="monotone"
                  dataKey="tritonMs"
                  name="StreamMind Triton"
                  stroke="#22d3ee"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="mambaMs"
                  name="PyTorch Parallel Scan"
                  stroke="#818cf8"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                />
                <Line
                  type="monotone"
                  dataKey="tfSdpaMs"
                  name="Transformer (SDPA)"
                  stroke="#f59e0b"
                  strokeWidth={2.5}
                  connectNulls={false}
                  dot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="tfVanillaMs"
                  name="Transformer (Vanilla)"
                  stroke="#ef4444"
                  strokeWidth={2}
                  connectNulls={false}
                  dot={{ r: 3 }}
                />
              </>
            ) : (
              <>
                <Line
                  type="monotone"
                  dataKey="mambaMemMb"
                  name="StreamMind"
                  stroke="#22d3ee"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="tfSdpaMemMb"
                  name="Transformer (SDPA)"
                  stroke="#f59e0b"
                  strokeWidth={2.5}
                  connectNulls={false}
                  dot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="tfVanillaMemMb"
                  name="Transformer (Vanilla)"
                  stroke="#ef4444"
                  strokeWidth={2}
                  connectNulls={false}
                  dot={{ r: 3 }}
                />
              </>
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-4 flex flex-wrap gap-2 text-xs text-slate-400">
        {visible
          .filter((r) => r.tfSdpaMs === null || r.tfVanillaMs === null)
          .map((r) => (
            <span
              key={r.label}
              className="rounded-full border border-rose-500/40 bg-rose-500/10 px-2.5 py-0.5 text-rose-300"
            >
              OOM @ {r.label}:{" "}
              {r.tfSdpaMs === null ? "Transformer SDPA & Vanilla" : "Transformer Vanilla"}
            </span>
          ))}
      </div>
    </div>
  );
}
