"use client";

import React from "react";

interface DecodeSignalVisualizerProps {
  phase: "fetching_manifest" | "decoding" | "loading_model";
  progressPct: number;
  modelLoadPct: number;
  framesDecoded: number;
  decodeFps: number;
  isV2: boolean;
  modelName: string;
}

/**
 * Lightweight, GPU-friendly Signal -> LLM Pipeline Visualizer.
 * Uses simple SVG stroke-dashoffset + data-driven bars (updated on each decoded SB,
 * zero 60Hz canvas/DOM repaints) so foreground WebGPU LDPC decoding stays at full speed.
 */
export function DecodeSignalVisualizer({
  phase,
  progressPct,
  modelLoadPct,
  framesDecoded,
  decodeFps,
  isV2,
  modelName,
}: DecodeSignalVisualizerProps) {
  const stage =
    phase === "fetching_manifest" ? 0 : phase === "decoding" ? 1 : 2;
  const seed = Math.floor(framesDecoded / 18) + (stage === 2 ? modelLoadPct : 0);

  // Deterministic PAM-8 signal bar heights driven by actual decoded progress (0 wasted timers)
  const signalBars = Array.from({ length: 16 }, (_, idx) => {
    const v = ((seed * 37 + idx * 19 + 7) % 8) + 1; // 8 PAM levels
    return Math.round((v / 8) * 100);
  });

  // 4x3 LDPC parity check grid
  const ldpcCells = Array.from({ length: 12 }, (_, idx) => {
    const active = ((seed + idx * 5) % 4) !== 0;
    return active;
  });

  const neuralFill = stage === 2 ? Math.max(15, modelLoadPct) : Math.round(progressPct * 0.7);

  return (
    <div className="mb-4 overflow-hidden rounded-2xl border border-[#14171F]/12 bg-[#0F1219] p-4 text-white shadow-inner">
      <div className="mb-3 flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-slate-400">
        <span className="inline-flex items-center gap-1.5 text-emerald-400">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
          Live Signal → Neural Weights Pipeline
        </span>
        <span className="text-slate-300">
          {stage === 2
            ? `Booting ${modelName} on WebGPU`
            : isV2
              ? "4K PAM-8 · QC-IRA-LDPC"
              : "1080p Luma · RS(255,204)"}
        </span>
      </div>

      {/* 4-Stage Visual Flow */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-11 sm:items-center">
        {/* Stage 1: Video Pixel Signal */}
        <div
          className={`sm:col-span-3 rounded-xl border p-2.5 transition-colors ${
            stage === 1
              ? "border-blue-500/60 bg-blue-950/35"
              : "border-white/10 bg-white/[0.03]"
          }`}
        >
          <div className="mb-1.5 flex items-center justify-between text-[10px] font-mono">
            <span className="text-blue-300 font-semibold">1. X SIGNAL</span>
            <span className="text-slate-400">{decodeFps > 0 ? `${decodeFps} fps` : "HLS"}</span>
          </div>
          <div className="flex h-10 items-end gap-[2px] rounded bg-black/40 p-1">
            {signalBars.map((h, i) => (
              <div
                key={i}
                className="flex-1 rounded-t-[1px] bg-gradient-to-t from-blue-600 to-cyan-300"
                style={{ height: `${h}%`, opacity: stage === 2 ? 0.45 : 0.9 }}
              />
            ))}
          </div>
          <div className="mt-1 text-[9px] font-mono text-slate-400 truncate">
            {isV2 ? "3840×2160 Gray PAM-8" : "1920×1080 Binary Luma"}
          </div>
        </div>

        {/* Animated Flow Arrow 1 */}
        <div className="hidden sm:flex sm:col-span-1 items-center justify-center">
          <svg viewBox="0 0 36 16" className="h-4 w-9">
            <line
              x1="2"
              y1="8"
              x2="28"
              y2="8"
              stroke={stage >= 1 ? "#38BDF8" : "#334155"}
              strokeWidth="2"
              strokeDasharray="6 6"
              strokeDashoffset={(seed % 6) * -4}
            />
            <polygon points="27,4 34,8 27,12" fill={stage >= 1 ? "#38BDF8" : "#334155"} />
          </svg>
        </div>

        {/* Stage 2: WebGPU LDPC + RS Error Correction */}
        <div
          className={`sm:col-span-3 rounded-xl border p-2.5 transition-colors ${
            stage === 1
              ? "border-emerald-500/60 bg-emerald-950/30"
              : "border-white/10 bg-white/[0.03]"
          }`}
        >
          <div className="mb-1.5 flex items-center justify-between text-[10px] font-mono">
            <span className="text-emerald-300 font-semibold">2. FEC + OPFS</span>
            <span className="text-slate-400">{progressPct}%</span>
          </div>
          <div className="grid h-10 grid-cols-6 gap-1 rounded bg-black/40 p-1.5">
            {ldpcCells.map((ok, i) => (
              <div
                key={i}
                className={`rounded-[2px] ${
                  stage === 2
                    ? "bg-emerald-400/80"
                    : ok
                      ? "bg-emerald-400/90"
                      : "bg-amber-400/75"
                }`}
              />
            ))}
          </div>
          <div className="mt-1 text-[9px] font-mono text-slate-400 truncate">
            WebGPU LDPC · SHA-256
          </div>
        </div>

        {/* Animated Flow Arrow 2 */}
        <div className="hidden sm:flex sm:col-span-1 items-center justify-center">
          <svg viewBox="0 0 36 16" className="h-4 w-9">
            <line
              x1="2"
              y1="8"
              x2="28"
              y2="8"
              stroke={stage === 2 ? "#A78BFA" : "#10B981"}
              strokeWidth="2"
              strokeDasharray="6 6"
              strokeDashoffset={(seed % 6) * -4}
            />
            <polygon points="27,4 34,8 27,12" fill={stage === 2 ? "#A78BFA" : "#10B981"} />
          </svg>
        </div>

        {/* Stage 3: Neural Weights -> WebGPU LLM */}
        <div
          className={`sm:col-span-3 rounded-xl border p-2.5 transition-colors ${
            stage === 2
              ? "border-violet-500/70 bg-violet-950/40"
              : "border-white/10 bg-white/[0.03]"
          }`}
        >
          <div className="mb-1.5 flex items-center justify-between text-[10px] font-mono">
            <span className="text-violet-300 font-semibold">3. WEBGPU LLM</span>
            <span className="text-slate-400">{stage === 2 ? `${modelLoadPct}%` : "READYING"}</span>
          </div>
          <div className="relative flex h-10 items-center justify-between rounded bg-black/40 px-2.5">
            <svg viewBox="0 0 110 34" className="h-full w-full">
              {/* Synapses */}
              {[6, 17, 28].map((y1) =>
                [8, 26].map((y2) => (
                  <line
                    key={`a-${y1}-${y2}`}
                    x1="14"
                    y1={y1}
                    x2="55"
                    y2={y2}
                    stroke={neuralFill > 35 ? "#8B5CF6" : "#334155"}
                    strokeWidth="1.2"
                    opacity="0.7"
                  />
                ))
              )}
              {[8, 26].map((y1) =>
                [6, 17, 28].map((y2) => (
                  <line
                    key={`b-${y1}-${y2}`}
                    x1="55"
                    y1={y1}
                    x2="96"
                    y2={y2}
                    stroke={neuralFill > 70 ? "#C4B5FD" : "#334155"}
                    strokeWidth="1.2"
                    opacity="0.7"
                  />
                ))
              )}
              {/* Input nodes */}
              {[6, 17, 28].map((y, idx) => (
                <circle
                  key={`in-${idx}`}
                  cx="14"
                  cy={y}
                  r="3.2"
                  fill={neuralFill > 10 ? "#60A5FA" : "#475569"}
                />
              ))}
              {/* Hidden nodes */}
              {[8, 26].map((y, idx) => (
                <circle
                  key={`hid-${idx}`}
                  cx="55"
                  cy={y}
                  r="3.6"
                  fill={neuralFill > 45 ? "#A78BFA" : "#475569"}
                />
              ))}
              {/* Output nodes */}
              {[6, 17, 28].map((y, idx) => (
                <circle
                  key={`out-${idx}`}
                  cx="96"
                  cy={y}
                  r="3.2"
                  fill={neuralFill > 80 ? "#34D399" : "#475569"}
                />
              ))}
            </svg>
          </div>
          <div className="mt-1 text-[9px] font-mono text-slate-400 truncate">
            ONNX → Local VRAM
          </div>
        </div>
      </div>
    </div>
  );
}
