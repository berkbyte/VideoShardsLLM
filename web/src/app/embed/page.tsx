"use client";

import React, { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import {
  OpticalScannerWidget,
  VectorStageLuma,
  VectorStageOpfs,
  VectorStageWebCodecs,
  VectorStageWebGpu,
  XMarkIcon,
} from "@/components/ArtVectors";
import { clearAllOpfsCache, getManifestKey } from "@/lib/opfs";
import type {
  ChatMessage,
  DecoderWorkerOutMessage,
  XManifest,
} from "@/lib/types";

type AppPhase =
  | "fetching_manifest"
  | "decoding"
  | "loading_model"
  | "ready"
  | "decode_only_done"
  | "error";

const STARTER_PROMPTS = [
  "How are your weights streamed from X videos?",
  "Explain WebGPU in two short sentences.",
  "Write a short poem about AI living inside video frames.",
];

const HOW_IT_WORKS_PLATES = [
  {
    step: "01",
    color: "text-[#FF5A36]",
    title: "X Video Luma Shards",
    desc: "Qwen3-1.7B 4-bit weights are stored inside 1080p X MP4 videos as 8×8 Luma blocks with 25% Reed-Solomon FEC.",
    Svg: VectorStageLuma,
  },
  {
    step: "02",
    color: "text-[#2563EB]",
    title: "Live WebCodecs Decode",
    desc: "mp4box.js streams video packets straight from X into hardware VideoDecoder — zero app install, zero disk downloads.",
    Svg: VectorStageWebCodecs,
  },
  {
    step: "03",
    color: "text-[#059669]",
    title: "SHA-256 Browser Sandbox",
    desc: "Shards are repaired with Reed-Solomon, verified with SHA-256, and kept in private browser memory/OPFS for instant re-open.",
    Svg: VectorStageOpfs,
  },
  {
    step: "04",
    color: "text-[#7C3AED]",
    title: "WebGPU + WASM (All OS)",
    desc: "Runs on your GPU via WebGPU or falls back to WASM on mobile & older devices. Works on Windows, macOS, Linux, iOS & Android.",
    Svg: VectorStageWebGpu,
  },
];

function EmbedPlayerInner() {
  const searchParams = useSearchParams();
  const manifestParam =
    searchParams.get("manifest") ||
    process.env.NEXT_PUBLIC_PROD_MANIFEST_URL ||
    process.env.NEXT_PUBLIC_DEFAULT_MANIFEST_URL ||
    "/prod/manifest.json";
  const tweetParam = searchParams.get("tweet");
  const proxyBase =
    searchParams.get("proxy") || process.env.NEXT_PUBLIC_PROXY_URL || "";
  const decodeOnly = searchParams.get("mode") === "decode-only";

  const [phase, setPhase] = useState<AppPhase>("fetching_manifest");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [warningMsg, setWarningMsg] = useState<string | null>(null);
  const [statusText, setStatusText] = useState("Connecting to X manifest...");
  const [showHowItWorks, setShowHowItWorks] = useState(false);

  const [manifest, setManifest] = useState<XManifest | null>(null);
  const [activeShardIdx, setActiveShardIdx] = useState(0);
  const [totalShards, setTotalShards] = useState(0);
  const [framesDecoded, setFramesDecoded] = useState(0);
  const [totalFrames, setTotalFrames] = useState(0);
  const [decodeFps, setDecodeFps] = useState(0);
  const [decodeBackend, setDecodeBackend] = useState<"webgpu" | "cpu" | null>(null);
  const [rsRepairedBytes, setRsRepairedBytes] = useState(0);
  const [verifiedShards, setVerifiedShards] = useState(0);
  const [cachedShards, setCachedShards] = useState(0);
  const [lastSha256, setLastSha256] = useState<string | null>(null);
  const [instantBoot, setInstantBoot] = useState(false);
  const [decodeDurationMs, setDecodeDurationMs] = useState(0);

  const [device, setDevice] = useState<"webgpu" | "wasm" | null>(null);
  const [opfsFilesServed, setOpfsFilesServed] = useState(0);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [tokensPerSec, setTokensPerSec] = useState(0);

  const decoderWorkersRef = useRef<Worker[]>([]);
  const inferenceWorkerRef = useRef<Worker | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const resolveManifest = useCallback(async (): Promise<XManifest> => {
    if (tweetParam) {
      const url = `${proxyBase.replace(/\/+$/, "")}/api/tweet?id=${encodeURIComponent(
        tweetParam
      )}`;
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch tweet manifest (HTTP ${resp.status})`);
      }
      const data = await resp.json();
      const text: string = data.text || "";
      const jsonStart = text.indexOf("{");
      const jsonEnd = text.lastIndexOf("}");
      if (jsonStart === -1 || jsonEnd === -1) {
        throw new Error("No valid manifest JSON found in tweet text.");
      }
      return JSON.parse(text.slice(jsonStart, jsonEnd + 1)) as XManifest;
    }

    let fetchUrl = manifestParam;
    if (!/^https?:\/\//i.test(fetchUrl) && !fetchUrl.startsWith("/")) {
      fetchUrl = `${proxyBase.replace(/\/+$/, "")}/${fetchUrl}/manifest.json`;
    }
    const resp = await fetch(fetchUrl);
    if (!resp.ok) {
      throw new Error(`Failed to load manifest (${fetchUrl}): HTTP ${resp.status}`);
    }
    return (await resp.json()) as XManifest;
  }, [manifestParam, proxyBase, tweetParam]);

  const startPipeline = useCallback(async () => {
    setPhase("fetching_manifest");
    setErrorMsg(null);
    setWarningMsg(null);
    setStatusText("Connecting to X manifest...");

    try {
      const loadedManifest = await resolveManifest();
      setManifest(loadedManifest);
      setTotalShards(loadedManifest.shards.length);
      const manifestKey = getManifestKey(loadedManifest);

      setPhase("decoding");
      setStatusText("Streaming X video shards via WebCodecs...");

      for (const w of decoderWorkersRef.current) w.terminate();
      decoderWorkersRef.current = [];

      const totalCount = loadedManifest.shards.length;
      const numWorkers = Math.min(3, Math.max(1, totalCount));
      const buckets: number[][] = Array.from({ length: numWorkers }, () => []);
      for (let i = 0; i < totalCount; i++) {
        buckets[i % numWorkers].push(i);
      }

      const tDecodeStart = performance.now();
      const workerFps = new Array<number>(numWorkers).fill(0);
      const shardFrames = new Array<number>(totalCount).fill(0);
      const shardTotals = loadedManifest.shards.map((s) => s.frames);
      const totalModelFrames = shardTotals.reduce((a, b) => a + b, 0);
      const verifiedSet = new Set<number>();
      const cachedSet = new Set<number>();
      let completedWorkers = 0;
      let totalRsAcc = 0;
      let hasFailed = false;

      const finishAllWorkers = () => {
        const allInstant = cachedSet.size === totalCount;
        const durationMs = Math.round(performance.now() - tDecodeStart);
        setInstantBoot(allInstant);
        setDecodeDurationMs(durationMs);
        setVerifiedShards(verifiedSet.size);
        setCachedShards(cachedSet.size);
        setRsRepairedBytes(totalRsAcc);

        for (const w of decoderWorkersRef.current) w.terminate();
        decoderWorkersRef.current = [];

        if (decodeOnly) {
          setPhase("decode_only_done");
          setStatusText("All shards decoded via WebCodecs and verified!");
          return;
        }

        setPhase("loading_model");
        setStatusText("Initializing Qwen3-1.7B in browser...");

        inferenceWorkerRef.current?.terminate();
        const iWorker = new Worker(
          new URL("../../workers/inference.worker.ts", import.meta.url),
          { type: "module" }
        );
        inferenceWorkerRef.current = iWorker;

        iWorker.onmessage = (iev: MessageEvent) => {
          const imsg = iev.data;
          if (imsg.type === "status") {
            setStatusText(imsg.message);
          } else if (imsg.type === "warning") {
            setWarningMsg(imsg.message);
          } else if (imsg.type === "ready") {
            setDevice(imsg.device);
            setOpfsFilesServed(imsg.opfsFilesServed || 0);
            if (imsg.warning) setWarningMsg(imsg.warning);
            setPhase("ready");
            setStatusText("Ready");
          } else if (imsg.type === "token") {
            setTokensPerSec(imsg.tokensPerSec);
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === "assistant") {
                copy[copy.length - 1] = {
                  ...last,
                  content: last.content + imsg.chunk,
                };
              }
              return copy;
            });
          } else if (imsg.type === "done") {
            setTokensPerSec(imsg.tokensPerSec);
            setIsGenerating(false);
          } else if (imsg.type === "error") {
            setIsGenerating(false);
            setErrorMsg(imsg.message);
            setPhase("error");
          }
        };

        iWorker.postMessage({
          type: "load",
          manifest: loadedManifest,
          manifestKey,
        });
      };

      buckets.forEach((indices, wIdx) => {
        const dWorker = new Worker(
          new URL("../../workers/decoder.worker.ts", import.meta.url),
          { type: "module" }
        );
        decoderWorkersRef.current.push(dWorker);

        dWorker.onmessage = (ev: MessageEvent<DecoderWorkerOutMessage>) => {
          if (hasFailed) return;
          const msg = ev.data;
          if (msg.type === "progress") {
            setActiveShardIdx(msg.shardIndex);
            setTotalShards(msg.totalShards);
            shardFrames[msg.shardIndex] = msg.framesDecoded;
            if (msg.totalFrames > 0) shardTotals[msg.shardIndex] = msg.totalFrames;
            if (msg.fps > 0) workerFps[wIdx] = msg.fps;
            if (msg.status === "cached") {
              verifiedSet.add(msg.shardIndex);
              cachedSet.add(msg.shardIndex);
              shardFrames[msg.shardIndex] = shardTotals[msg.shardIndex];
            } else if (msg.status === "done") {
              verifiedSet.add(msg.shardIndex);
              shardFrames[msg.shardIndex] = shardTotals[msg.shardIndex];
              totalRsAcc += msg.rsCorrectedBytes;
              workerFps[wIdx] = 0;
            }
            if (msg.lastShardSha256) setLastSha256(msg.lastShardSha256);
            if (msg.decodeBackend) setDecodeBackend(msg.decodeBackend);

            const sumFrames = shardFrames.reduce((a, b) => a + b, 0);
            const sumFps = Math.round(workerFps.reduce((a, b) => a + b, 0) * 10) / 10;
            setFramesDecoded(sumFrames);
            setTotalFrames(totalModelFrames);
            if (sumFps > 0) setDecodeFps(sumFps);
            setVerifiedShards(verifiedSet.size);
            setCachedShards(cachedSet.size);
            setRsRepairedBytes(totalRsAcc);

            if (msg.status === "cached") {
              setStatusText(
                `Shard ${msg.shardIndex + 1}/${msg.totalShards} ready from browser sandbox`
              );
            } else if (msg.status === "fetching") {
              setStatusText(
                `Streaming shard ${msg.shardIndex + 1}/${msg.totalShards} from X...`
              );
            } else if (msg.status === "decoding") {
              setStatusText(
                `WebCodecs (${numWorkers}×): ${sumFrames.toLocaleString()}/${totalModelFrames.toLocaleString()} frames`
              );
            } else if (msg.status === "verifying") {
              setStatusText(
                `Verifying SHA-256 for shard ${msg.shardIndex + 1}/${msg.totalShards}...`
              );
            }
          } else if (msg.type === "complete") {
            completedWorkers++;
            if (completedWorkers === numWorkers) {
              finishAllWorkers();
            }
          } else if (msg.type === "error") {
            hasFailed = true;
            setErrorMsg(msg.message);
            setPhase("error");
            for (const w of decoderWorkersRef.current) w.terminate();
            decoderWorkersRef.current = [];
          }
        };

        dWorker.postMessage({
          type: "start",
          manifest: loadedManifest,
          manifestKey,
          shardIndices: indices,
          saveManifest: wIdx === 0,
        });
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setPhase("error");
    }
  }, [decodeOnly, resolveManifest]);

  useEffect(() => {
    startPipeline();
    return () => {
      for (const w of decoderWorkersRef.current) w.terminate();
      decoderWorkersRef.current = [];
      inferenceWorkerRef.current?.terminate();
    };
  }, [startPipeline]);

  const handleClearCache = async () => {
    for (const w of decoderWorkersRef.current) w.terminate();
    decoderWorkersRef.current = [];
    inferenceWorkerRef.current?.terminate();
    await clearAllOpfsCache();
    setMessages([]);
    setCachedShards(0);
    setVerifiedShards(0);
    setInstantBoot(false);
    setLastSha256(null);
    setRsRepairedBytes(0);
    startPipeline();
  };

  const handleOpenNewTab = () => {
    window.open(window.location.href, "_blank", "noopener,noreferrer");
  };

  const submitPrompt = (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || isGenerating || phase !== "ready" || !inferenceWorkerRef.current) {
      return;
    }
    const nextMessages: ChatMessage[] = [
      ...messages,
      { role: "user", content: trimmed },
    ];
    setMessages([...nextMessages, { role: "assistant", content: "" }]);
    setInput("");
    setIsGenerating(true);
    setTokensPerSec(0);

    inferenceWorkerRef.current.postMessage({
      type: "generate",
      messages: nextMessages,
      maxNewTokens: 256,
    });
  };

  const handleSend = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    submitPrompt(input);
  };

  const shardProgressPct =
    totalFrames > 0
      ? Math.min(100, Math.round((framesDecoded / totalFrames) * 100))
      : totalShards > 0
      ? Math.min(100, Math.round((verifiedShards / totalShards) * 100))
      : 0;

  return (
    <div className="h-[100dvh] w-full flex flex-col bg-[#FAF8F4] text-[#12141A] overflow-hidden select-none relative">
      {/* Bright Responsive Header */}
      <header className="flex items-center justify-between px-3 py-2 border-b border-[#E6E1D8] bg-white/95 backdrop-blur shrink-0 gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <div className="w-6 h-6 rounded-lg bg-gradient-to-br from-[#FF5A36] via-[#2563EB] to-[#059669] flex items-center justify-center shrink-0">
            <span className="font-mono-tech text-[9px] font-bold text-white">
              VS
            </span>
          </div>
          <span className="font-serif-display text-lg leading-none tracking-tight truncate">
            VideoShards<span className="italic text-[#2563EB]">LLM</span>
          </span>
          {manifest && (
            <span className="font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-[#FAF8F4] border border-[#E6E1D8] text-[#5A5F6D] truncate hidden sm:inline">
              {manifest.model_id.split("/").pop()?.replace("-ONNX", "")}
            </span>
          )}
          {device && (
            <span
              className={`font-mono-tech text-[10px] px-2 py-0.5 rounded-full uppercase font-semibold ${
                device === "webgpu"
                  ? "bg-[#ECFDF5] text-[#059669] border border-[#059669]/30"
                  : "bg-[#EFF6FF] text-[#2563EB] border border-[#2563EB]/30"
              }`}
            >
              {device}
            </span>
          )}
          {instantBoot && (
            <span className="font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-[#F5F3FF] text-[#7C3AED] border border-[#7C3AED]/25 hidden md:inline">
              Instant Boot
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setShowHowItWorks((v) => !v)}
            className={`text-[11px] font-medium px-2.5 py-1 rounded-lg border transition cursor-pointer ${
              showHowItWorks
                ? "bg-[#2563EB] border-[#2563EB] text-white"
                : "bg-white border-[#E6E1D8] hover:border-[#2563EB] text-[#12141A]"
            }`}
          >
            How it works
          </button>
          <button
            type="button"
            onClick={handleOpenNewTab}
            title="Open full screen in a new tab (great for mobile)"
            className="text-[11px] font-medium px-2.5 py-1 rounded-lg bg-white border border-[#E6E1D8] hover:border-[#12141A] text-[#12141A] transition cursor-pointer"
          >
            New Tab
          </button>
          <button
            type="button"
            onClick={handleClearCache}
            title="Clear browser sandbox cache"
            className="text-[11px] font-medium px-2 py-1 rounded-lg bg-white border border-[#E6E1D8] hover:border-[#FF5A36] hover:text-[#FF5A36] text-[#5A5F6D] transition cursor-pointer"
          >
            Clear
          </button>
        </div>
      </header>

      {/* Bright Colorful "How It Works" Drawer */}
      {showHowItWorks && (
        <div className="absolute inset-x-0 top-[45px] bottom-0 z-30 bg-[#FAF8F4]/98 backdrop-blur-md p-4 overflow-y-auto flex flex-col justify-between gap-4 border-t border-[#E6E1D8]">
          <div className="space-y-3 max-w-xl mx-auto w-full">
            <div className="flex items-end justify-between border-b border-[#E6E1D8] pb-2.5">
              <div>
                <div className="font-mono-tech text-[10px] uppercase tracking-widest text-[#2563EB] font-semibold">
                  Zero Installs · Direct from X Videos
                </div>
                <h2 className="font-serif-display text-2xl text-[#12141A] leading-tight">
                  How <span className="italic text-[#FF5A36]">VideoShardsLLM</span> Works
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setShowHowItWorks(false)}
                className="text-xs font-medium px-3 py-1 rounded-lg bg-white border border-[#E6E1D8] hover:border-[#12141A] text-[#12141A] cursor-pointer"
              >
                Close ✕
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {HOW_IT_WORKS_PLATES.map(({ step, color, title, desc, Svg }) => (
                <div
                  key={step}
                  className="rounded-2xl border border-[#E6E1D8] bg-white overflow-hidden shadow-xs flex flex-col"
                >
                  <div className="border-b border-[#EFECE4] bg-[#FAF8F4]/70 p-2">
                    <Svg className="w-full h-20" />
                  </div>
                  <div className="p-3 space-y-1">
                    <div className="flex items-center gap-1.5">
                      <span className={`font-mono-tech text-[10px] font-bold ${color}`}>
                        {step}
                      </span>
                      <span className="font-serif-display text-base text-[#12141A]">
                        {title}
                      </span>
                    </div>
                    <p className="text-[11px] text-[#5A5F6D] leading-relaxed">
                      {desc}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="max-w-xl mx-auto w-full pt-2 border-t border-[#E6E1D8] flex flex-wrap items-center justify-between gap-2 font-mono-tech text-[10px] text-[#5A5F6D]">
            <span>Win · Mac · Linux · iOS · Android</span>
            <a
              href="https://x.com/besiktaspokemon"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-[#12141A] hover:text-[#2563EB] font-semibold transition"
            >
              <XMarkIcon className="w-2.5 h-2.5" />
              <span>x.com/besiktaspokemon</span>
            </a>
          </div>
        </div>
      )}

      {warningMsg && (
        <div className="px-3 py-1.5 bg-[#FFFBEB] border-b border-[#F59E0B]/30 text-[#92400E] text-[11px] shrink-0">
          ⚠ {warningMsg}
        </div>
      )}

      {/* Main Body */}
      {phase !== "ready" ? (
        <div className="flex-1 flex flex-col items-center justify-center p-4 gap-3 overflow-y-auto studio-dots">
          <div className="w-full max-w-md rounded-3xl border border-[#E6E1D8] bg-white p-5 space-y-3.5 shadow-lg shadow-[#12141A]/5">
            <OpticalScannerWidget active={phase === "decoding" || phase === "loading_model"} />

            <div className="flex items-center justify-between text-xs">
              <span className="text-[#12141A] font-medium truncate pr-2">
                {statusText}
              </span>
              <span className="font-mono-tech text-[#2563EB] font-bold shrink-0">
                {shardProgressPct}%
              </span>
            </div>

            <div className="w-full h-2 rounded-full bg-[#EFECE4] overflow-hidden">
              <div
                className="h-full rounded-full bg-gradient-to-r from-[#FF5A36] via-[#2563EB] to-[#059669] transition-all duration-150"
                style={{ width: `${shardProgressPct}%` }}
              />
            </div>

            {/* Colorful Telemetry Cards */}
            <div className="grid grid-cols-2 gap-2">
              <div className="p-2.5 rounded-2xl bg-[#FFF5F2] border border-[#FF5A36]/20">
                <div className="font-mono-tech text-[9px] text-[#FF5A36] uppercase tracking-wider font-semibold">
                  Active Shard
                </div>
                <div className="font-mono-tech text-sm font-bold text-[#12141A]">
                  {totalShards > 0
                    ? `${Math.min(activeShardIdx + 1, totalShards)} / ${totalShards}`
                    : "—"}
                </div>
              </div>

              <div className="p-2.5 rounded-2xl bg-[#EFF6FF] border border-[#2563EB]/20">
                <div className="font-mono-tech text-[9px] text-[#2563EB] uppercase tracking-wider font-semibold">
                  {decodeBackend === "webgpu" ? "WebGPU Shader FPS" : "WebCodecs Speed"}
                </div>
                <div className="font-mono-tech text-sm font-bold text-[#2563EB]">
                  {decodeFps > 0 ? `${decodeFps} FPS` : instantBoot ? "Instant" : "—"}
                </div>
              </div>

              <div className="p-2.5 rounded-2xl bg-[#ECFDF5] border border-[#059669]/20">
                <div className="font-mono-tech text-[9px] text-[#059669] uppercase tracking-wider font-semibold">
                  RS Repaired
                </div>
                <div className="font-mono-tech text-sm font-bold text-[#12141A]">
                  {rsRepairedBytes} B
                </div>
              </div>

              <div className="p-2.5 rounded-2xl bg-[#F5F3FF] border border-[#7C3AED]/20">
                <div className="font-mono-tech text-[9px] text-[#7C3AED] uppercase tracking-wider font-semibold">
                  SHA-256 Status
                </div>
                <div className="font-mono-tech text-xs font-bold text-[#7C3AED] truncate">
                  {instantBoot
                    ? "Cached — Instant Boot"
                    : verifiedShards > 0
                    ? `✓ ${verifiedShards}/${totalShards} Verified`
                    : "Streaming..."}
                </div>
              </div>
            </div>

            {lastSha256 && (
              <div
                data-testid="sha256-badge"
                className="px-3 py-1.5 rounded-xl bg-[#ECFDF5] border border-[#059669]/25 font-mono-tech text-[10px] text-[#059669] truncate"
              >
                ✓ SHA-256: {lastSha256}
              </div>
            )}

            {phase === "decode_only_done" && (
              <div
                data-testid="decode-only-complete"
                className="p-3 rounded-2xl bg-[#ECFDF5] border border-[#059669]/35 text-xs text-[#065F46] space-y-1"
              >
                <div className="font-semibold">
                  WebCodecs → Sandbox Verification Passed!
                </div>
                <div className="font-mono-tech text-[10px]">
                  Shards: {verifiedShards}/{totalShards} · Time: {decodeDurationMs} ms ·
                  Status: {instantBoot ? "Cached — Instant Boot" : "Verified"}
                </div>
              </div>
            )}

            {phase === "error" && errorMsg && (
              <div
                data-testid="error-banner"
                className="p-3 rounded-2xl bg-[#FFF1ED] border border-[#FF5A36]/40 text-xs text-[#9A3412] space-y-2"
              >
                <div className="font-semibold">Connection / Decode Notice</div>
                <div className="font-mono-tech text-[10px] break-all">
                  {errorMsg}
                </div>
                <button
                  type="button"
                  onClick={startPipeline}
                  className="px-3 py-1 rounded-lg bg-[#FF5A36] text-white text-xs font-semibold cursor-pointer"
                >
                  Retry
                </button>
              </div>
            )}

            <div className="pt-1 flex items-center justify-between font-mono-tech text-[10px] text-[#5A5F6D]">
              <span>No downloads · Streams directly from X</span>
              <a
                href="https://x.com/besiktaspokemon"
                target="_blank"
                rel="noopener noreferrer"
                className="text-[#12141A] hover:text-[#2563EB] font-medium transition"
              >
                @besiktaspokemon
              </a>
            </div>
          </div>
        </div>
      ) : (
        /* Bright Chat Interface (Ready State) */
        <div className="flex-1 flex flex-col min-h-0">
          <div className="flex items-center justify-between px-3 py-1.5 bg-[#FAF8F4] border-b border-[#E6E1D8] font-mono-tech text-[10px] text-[#5A5F6D] shrink-0">
            <span>
              X Shards ✓ ({verifiedShards}/{totalShards}) · {opfsFilesServed} files
              {instantBoot ? " · Instant Boot" : ""}
            </span>
            <span data-testid="tps-badge" className="text-[#059669] font-bold">
              {tokensPerSec > 0 ? `${tokensPerSec} tok/s` : "Ready"}
            </span>
          </div>

          <div
            data-testid="chat-messages"
            className="flex-1 overflow-y-auto p-3.5 space-y-3 select-text"
          >
            {messages.length === 0 && (
              <div className="h-full flex flex-col items-center justify-center text-center gap-4 px-4">
                <div className="space-y-1.5">
                  <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#ECFDF5] border border-[#059669]/25 font-mono-tech text-[10px] text-[#059669] font-semibold">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#059669]" />
                    Zero External AI Servers · Direct from X Videos
                  </div>
                  <div className="font-serif-display text-3xl text-[#12141A]">
                    Ready to chat with{" "}
                    <span className="italic text-[#2563EB]">Qwen3-1.7B</span>
                  </div>
                  <div className="text-[#5A5F6D] text-xs max-w-sm mx-auto">
                    Every weight tensor was streamed from X video shards and
                    mounted right inside your browser.
                  </div>
                </div>
                <div className="flex flex-wrap items-center justify-center gap-2 max-w-md">
                  {STARTER_PROMPTS.map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => submitPrompt(p)}
                      className="text-[11px] px-3 py-1.5 rounded-full bg-white border border-[#E6E1D8] hover:border-[#2563EB] hover:text-[#2563EB] text-[#12141A] transition cursor-pointer shadow-2xs"
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((m, idx) => (
              <div
                key={idx}
                className={`flex ${
                  m.role === "user" ? "justify-end" : "justify-start"
                }`}
              >
                <div
                  data-role={m.role}
                  className={`max-w-[85%] rounded-2xl px-3.5 py-2.5 text-xs sm:text-sm leading-relaxed whitespace-pre-wrap shadow-2xs ${
                    m.role === "user"
                      ? "bg-[#2563EB] text-white font-medium"
                      : "bg-white border border-[#E6E1D8] text-[#12141A]"
                  }`}
                >
                  {m.content || (isGenerating && idx === messages.length - 1 ? "▍" : "")}
                </div>
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>

          <form
            onSubmit={handleSend}
            className="p-2.5 border-t border-[#E6E1D8] bg-white flex items-center gap-2 shrink-0"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={isGenerating}
              placeholder="Ask VideoShardsLLM anything..."
              className="flex-1 bg-[#FAF8F4] border border-[#E6E1D8] focus:border-[#2563EB] rounded-xl px-3.5 py-2 text-xs sm:text-sm text-[#12141A] placeholder-[#8A8F9D] outline-none transition"
            />
            <button
              type="submit"
              disabled={isGenerating || !input.trim()}
              className="px-4 py-2 rounded-xl bg-[#2563EB] hover:bg-[#1D4ED8] disabled:opacity-40 text-white font-semibold text-xs sm:text-sm transition cursor-pointer"
            >
              {isGenerating ? "..." : "Send"}
            </button>
          </form>
        </div>
      )}
    </div>
  );
}

export default function EmbedPage() {
  return (
    <Suspense
      fallback={
        <div className="h-[100dvh] w-full bg-[#FAF8F4] text-[#5A5F6D] font-mono-tech flex items-center justify-center text-xs">
          Loading VideoShardsLLM...
        </div>
      }
    >
      <EmbedPlayerInner />
    </Suspense>
  );
}
