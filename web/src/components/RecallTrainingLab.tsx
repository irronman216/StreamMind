"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface RecallRow {
  task: string;
  mamba: number;
  hybrid: number;
  transformer: number;
}

export interface TrainingRow {
  step: number;
  mamba: number;
  transformer: number;
  lti: number;
}

export function RecallTrainingLab({
  recall,
  trainingCurves,
}: {
  recall: RecallRow[];
  trainingCurves: TrainingRow[];
}) {
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
        <h3 className="text-lg font-semibold text-white">Recall Lab (Passkey & MQAR)</h3>
        <p className="mb-4 text-sm text-slate-400">
          Where pure SSMs lose on exact recall—and how periodic attention layers in HybridLM recover it.
        </p>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={recall}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="task" stroke="#94a3b8" />
              <YAxis domain={[0, 1]} stroke="#94a3b8" />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  borderColor: "#334155",
                  borderRadius: "0.75rem",
                }}
              />
              <Legend />
              <Bar dataKey="mamba" name="StreamMind" fill="#22d3ee" radius={[4, 4, 0, 0]} />
              <Bar dataKey="hybrid" name="HybridLM" fill="#a78bfa" radius={[4, 4, 0, 0]} />
              <Bar dataKey="transformer" name="Transformer" fill="#f59e0b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
        <h3 className="text-lg font-semibold text-white">Training & Selectivity Ablation</h3>
        <p className="mb-4 text-sm text-slate-400">
          Loss curves comparing StreamMind, parameter-matched Transformer, and fixed LTI SSM.
        </p>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={trainingCurves}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="step" stroke="#94a3b8" />
              <YAxis stroke="#94a3b8" />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  borderColor: "#334155",
                  borderRadius: "0.75rem",
                }}
              />
              <Legend />
              <Line type="monotone" dataKey="mamba" name="StreamMind" stroke="#22d3ee" strokeWidth={2.5} />
              <Line type="monotone" dataKey="transformer" name="Transformer" stroke="#f59e0b" strokeWidth={2.5} />
              <Line type="monotone" dataKey="lti" name="Fixed LTI Ablation" stroke="#f43f5e" strokeWidth={2} strokeDasharray="4 4" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
