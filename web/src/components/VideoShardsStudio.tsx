"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { XMarkIcon } from "@/components/ArtVectors";
import { clearAllOpfsCache, getManifestKey } from "@/lib/opfs";
import type {
  ChatMessage,
  DecoderWorkerOutMessage,
  PerfExperiments,
  PerfSbRecord,
  PerfWindowEvent,
  XManifest,
} from "@/lib/types";

const MAX_PERF_RECORDS = 2000;
const MAX_WINDOW_EVENTS = 500;

function nowEpochMs(): number {
  return performance.timeOrigin + performance.now();
}

type AppPhase = "idle" | "fetching_manifest" | "decoding" | "loading_model" | "ready" | "error";

interface ModelCatalogItem {
  id: "v2" | "gemma4" | "prod";
  name: string;
  badge: string;
  codecLabel: string;
  specLine: string;
  vramLabel: string;
  manifestUrl: string;
  defaultTweetUrl: string;
  tweetHandle: string;
  tweetSummary: string;
  previewGif: string;
}

const MODEL_CATALOG: ModelCatalogItem[] = [
  {
    id: "v2",
    name: "Qwen3-4B-Instruct",
    badge: "v2 · 4K · 1 Video",
    codecLabel: "4K 4×4 PAM-8 + Z=64 QC-IRA-LDPC + VS2Z",
    specLine: "4B params · q4f16 · 1 Single 52m 4K X Video · 19,008 frames",
    vramLabel: "~3.5 GB VRAM",
    manifestUrl: "/v2/manifest.json",
    defaultTweetUrl: "https://x.com/besiktaspokemon/status/2135162400349262301",
    tweetHandle: "@besiktaspokemon",
    tweetSummary:
      "Entire 4-billion-parameter Qwen3-4B-Instruct stored inside ONE 52-minute 4K X video (3840×2160 @ 6 fps, 25× fewer frames than v1).",
    previewGif: "/previews/v2-4k.jpg",
  },
  {
    id: "gemma4",
    name: "Gemma 4 E2B Instruct",
    badge: "v2 · 4K · Google",
    codecLabel: "4K 4×4 PAM-8 + Z=64 QC-IRA-LDPC + VS2Z",
    specLine: "Google Gemma 4 E2B QAT · q2f16 · 1 Single 4K X Video · Multimodal",
    vramLabel: "~2.9 GB VRAM",
    manifestUrl: "/gemma4/manifest.json",
    defaultTweetUrl: "https://x.com/besiktaspokemon/status/2135858378761273791",
    tweetHandle: "@besiktaspokemon",
    tweetSummary:
      "Google's latest Gemma 4 E2B Instruct (QAT) stored losslessly inside ONE 4K X video and decoded live onto WebGPU via Transformers.js v4.",
    previewGif: "/previews/gemma4-4k.jpg",
  },
  {
    id: "prod",
    name: "Qwen3-1.7B",
    badge: "v1 · 1080p · Live",
    codecLabel: "1080p 8×8 Luma + WebGPU Shader + RS(255,204)",
    specLine: "1.7B params · q4f16 · 28 X Video Replies · 1920×1080",
    vramLabel: "~1.9 GB VRAM",
    manifestUrl: "/prod/manifest.json",
    defaultTweetUrl: "https://x.com/besiktaspokemon/status/2134327925553971459",
    tweetHandle: "@besiktaspokemon",
    tweetSummary:
      "Entire 1.7-billion-parameter Qwen3-1.7B stored across 28 1080p H.264 X video replies — 100% bit-exact SHA-256 recovery.",
    previewGif: "/previews/v1-1080p.jpg",
  },
];

const STARTER_PROMPTS = [
  "How are your weights streamed out of an X video?",
  "Write a fast TypeScript binary search in 10 lines.",
  "Explain WebGPU in two short sentences.",
];

export function VideoShardsStudio() {
  const [selectedId, setSelectedId] = useState<"v2" | "gemma4" | "prod">("prod");
  const [catalogManifests, setCatalogManifests] = useState<Record<string, XManifest | null>>({});

  const [phase, setPhase] = useState<AppPhase>("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [warningMsg, setWarningMsg] = useState<string | null>(null);
  const [statusText, setStatusText] = useState("Ready to stream model weights from X.");

  const [activeShardIdx, setActiveShardIdx] = useState(0);
  const [totalShards, setTotalShards] = useState(0);
  const [framesDecoded, setFramesDecoded] = useState(0);
  const [totalFrames, setTotalFrames] = useState(0);
  const [decodeFps, setDecodeFps] = useState(0);
  const [decodeBackend, setDecodeBackend] = useState<"webgpu" | "cpu" | null>(null);
  const [decodeGpuLabel, setDecodeGpuLabel] = useState<string | null>(null);
  const [rsRepairedBytes, setRsRepairedBytes] = useState(0);
  const [verifiedShards, setVerifiedShards] = useState(0);
  const [cachedShards, setCachedShards] = useState(0);
  const [lastSha256, setLastSha256] = useState<string | null>(null);
  const [timingNote, setTimingNote] = useState<string | null>(null);
  const [instantBoot, setInstantBoot] = useState(false);

  const [device, setDevice] = useState<"webgpu" | "wasm" | null>(null);
  const [gpuName, setGpuName] = useState<string | null>(null);
  const [isIntegratedGpu, setIsIntegratedGpu] = useState(false);
  const [opfsFilesServed, setOpfsFilesServed] = useState(0);
  const [modelLoadPct, setModelLoadPct] = useState(0);
  const [modelLoadLabel, setModelLoadLabel] = useState<string>("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [tokensPerSec, setTokensPerSec] = useState(0);

  const decoderWorkersRef = useRef<Worker[]>([]);
  const inferenceWorkerRef = useRef<Worker | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  // Low-overhead ?perf=1 diagnostic mode (OFF by default — zero overhead when disabled)
  const [perfEnabled, setPerfEnabled] = useState(false);
  const [perfExperiments, setPerfExperiments] = useState<PerfExperiments>({
    videoMode: "auto",
    uiMode: "normal",
    optimizeForLatency: true,
    localTest: false,
  });
  const [customV2ManifestUrl, setCustomV2ManifestUrl] = useState<string | null>(null);
  const perfRunIdRef = useRef<string>("");
  const perfSbRecordsRef = useRef<PerfSbRecord[]>([]);
  const perfWindowEventsRef = useRef<PerfWindowEvent[]>([]);
  const lastUiPaintMsRef = useRef<number>(0);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    const isPerf = params.get("perf") === "1";
    const vParam = params.get("video");
    const uParam = params.get("ui");
    const lParam = params.get("lowlat");
    const mParam = params.get("manifest");
    const isLocalTest = params.get("localtest") === "1";

    const exps: PerfExperiments = {
      videoMode: vParam === "hw" || vParam === "sw" ? vParam : "auto",
      uiMode: uParam === "normal" || uParam === "minimal" ? uParam : "noanim",
      optimizeForLatency: lParam === "0" ? false : true,
      localTest: isLocalTest,
    };
    setPerfEnabled(isPerf);
    setPerfExperiments(exps);
    if (mParam && mParam.startsWith("/") && !mParam.startsWith("//")) {
      setCustomV2ManifestUrl(mParam);
    }

    if (!isPerf) return;

    const recordWinEvent = (evName: string) => {
      const rec: PerfWindowEvent = {
        ts: nowEpochMs(),
        event: evName,
        visibilityState: document.visibilityState,
        hasFocus: document.hasFocus(),
      };
      const arr = perfWindowEventsRef.current;
      arr.push(rec);
      if (arr.length > MAX_WINDOW_EVENTS) arr.shift();
      for (const w of decoderWorkersRef.current) {
        w.postMessage({
          type: "window_state",
          ts: rec.ts,
          event: rec.event,
          visibilityState: rec.visibilityState,
          hasFocus: rec.hasFocus,
        });
      }
    };

    recordWinEvent("init");
    const onVis = () => recordWinEvent("visibilitychange");
    const onFocus = () => recordWinEvent("focus");
    const onBlur = () => recordWinEvent("blur");
    const onHide = () => recordWinEvent("pagehide");
    const onShow = () => recordWinEvent("pageshow");

    document.addEventListener("visibilitychange", onVis);
    window.addEventListener("focus", onFocus);
    window.addEventListener("blur", onBlur);
    window.addEventListener("pagehide", onHide);
    window.addEventListener("pageshow", onShow);

    (window as unknown as Record<string, unknown>).__VIDEOSHARDS_PERF__ = () => ({
      runId: perfRunIdRef.current,
      experiments: exps,
      windowEvents: perfWindowEventsRef.current,
      sbRecords: perfSbRecordsRef.current,
    });

    return () => {
      document.removeEventListener("visibilitychange", onVis);
      window.removeEventListener("focus", onFocus);
      window.removeEventListener("blur", onBlur);
      window.removeEventListener("pagehide", onHide);
      window.removeEventListener("pageshow", onShow);
    };
  }, []);

  // Preload both manifests so UI immediately shows live availability + video preview!
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const results: Record<string, XManifest | null> = {};
      for (const item of MODEL_CATALOG) {
        const url = item.id === "v2" && customV2ManifestUrl ? customV2ManifestUrl : item.manifestUrl;
        try {
          const r = await fetch(url);
          if (r.ok) {
            results[item.id] = (await r.json()) as XManifest;
          } else {
            results[item.id] = null;
          }
        } catch {
          results[item.id] = null;
        }
      }
      if (!cancelled) {
        setCatalogManifests(results);
        // Auto-select v2-4K if its live X 4K URL is populated, otherwise default to live v1!
        const v2Url = results.v2?.shards?.[0]?.url || "";
        if (v2Url.length > 0) {
          setSelectedId("v2");
        } else {
          setSelectedId("prod");
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [customV2ManifestUrl]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    return () => {
      for (const w of decoderWorkersRef.current) w.terminate();
      inferenceWorkerRef.current?.terminate();
    };
  }, []);

  const selectedModel = MODEL_CATALOG.find((m) => m.id === selectedId) || MODEL_CATALOG[1];
  const activeManifest = catalogManifests[selectedId] || null;
  const isModelLive = Boolean(activeManifest && activeManifest.shards?.[0]?.url);

  const stopWorkers = useCallback(() => {
    for (const w of decoderWorkersRef.current) w.terminate();
    decoderWorkersRef.current = [];
    inferenceWorkerRef.current?.terminate();
    inferenceWorkerRef.current = null;
  }, []);

  const handleSelectModel = (id: "v2" | "gemma4" | "prod") => {
    if (id === selectedId) return;
    stopWorkers();
    setSelectedId(id);
    setPhase("idle");
    setErrorMsg(null);
    setWarningMsg(null);
    setMessages([]);
    setActiveShardIdx(0);
    setVerifiedShards(0);
    setCachedShards(0);
    setFramesDecoded(0);
    setTotalFrames(0);
    setDecodeFps(0);
    setRsRepairedBytes(0);
    setLastSha256(null);
    setDevice(null);
    setStatusText("Ready to stream model weights from X.");
  };

  const launchModel = useCallback(async () => {
    const m = catalogManifests[selectedId];
    if (!m || !m.shards?.[0]?.url) {
      setErrorMsg("This model's X video URL is not linked yet. Select Qwen3-1.7B (Live) to run now.");
      setPhase("error");
      return;
    }

    stopWorkers();
    setPhase("decoding");
    setErrorMsg(null);
    setWarningMsg(null);
    setStatusText(
      m.v === 2
        ? "Streaming single 4K X video via WebCodecs + QC-IRA-LDPC..."
        : "Streaming 28 X video shards via WebCodecs + WebGPU..."
    );
    setTotalShards(m.shards.length);
    setVerifiedShards(0);
    setCachedShards(0);
    setRsRepairedBytes(0);
    setFramesDecoded(0);
    setTotalFrames(m.shards[0]?.frames || 0);

    const baseManifestKey = getManifestKey(m);
    const manifestKey = perfExperiments.localTest ? `perf_test_${baseManifestKey}` : baseManifestKey;
    const runId = `run_${Date.now().toString(36)}`;
    perfRunIdRef.current = runId;
    if (perfEnabled) {
      perfSbRecordsRef.current = [];
    }
    lastUiPaintMsRef.current = 0;
    const totalCount = m.shards.length;
    const isV2Parallel = false; // Single GPUDevice avoids D3D12 multi-device thrashing; 8-segment prefetch saturates network
    const workerCount = m.v === 2 ? 1 : Math.min(4, Math.max(1, totalCount));
    const buckets: number[][] = Array.from({ length: workerCount }, () => []);
    if (isV2Parallel) {
      for (let wi = 0; wi < workerCount; wi++) buckets[wi] = [0];
    } else {
      for (let idx = 0; idx < totalCount; idx++) {
        buckets[idx % workerCount].push(idx);
      }
    }

    const doneSet = new Set<number>();
    const cachedSet = new Set<number>();
    const shardFrames = new Map<string, number>();
    const shardFps = new Map<string, number>();
    const shardRs = new Map<string, number>();

    try {
      await new Promise<void>((resolve, reject) => {
        let finishedWorkers = 0;
        let failed = false;

        // Wire MessageChannels from v2 sub-workers (1, 2) -> Coordinator (worker 0)
        const v2Channels = isV2Parallel
          ? Array.from({ length: workerCount - 1 }, () => new MessageChannel())
          : [];

        for (let wi = 0; wi < workerCount; wi++) {
          const worker = new Worker(
            new URL("../workers/decoder.worker.ts", import.meta.url),
            { type: "module" }
          );
          decoderWorkersRef.current.push(worker);

          worker.onmessage = (ev: MessageEvent<DecoderWorkerOutMessage>) => {
            if (failed) return;
            const msg = ev.data;
            if (msg.type === "progress") {
              if (perfEnabled && msg.perfRecord) {
                const arr = perfSbRecordsRef.current;
                arr.push(msg.perfRecord);
                if (arr.length > MAX_PERF_RECORDS) arr.shift();
              }

              // Throttle React state updates in perf mode so per-SB perfRecord never causes extra repaints
              const nowMs = performance.now();
              const isTerminalStatus = msg.status === "cached" || msg.status === "done" || msg.status === "fetching";
              const uiInterval = perfExperiments.uiMode === "minimal" ? 2000 : 750;
              if (perfEnabled && !isTerminalStatus && nowMs - lastUiPaintMsRef.current < uiInterval) {
                return;
              }
              lastUiPaintMsRef.current = nowMs;

              setActiveShardIdx(msg.shardIndex);
              if (msg.decodeBackend) setDecodeBackend(msg.decodeBackend);
              if (msg.decodeGpuLabel) setDecodeGpuLabel(msg.decodeGpuLabel);
              if (msg.lastShardSha256) setLastSha256(msg.lastShardSha256);
              if (msg.timingNote) setTimingNote(msg.timingNote);

              const statKey = isV2Parallel ? `${wi}:${msg.shardIndex}` : String(msg.shardIndex);
              shardFrames.set(statKey, msg.framesDecoded);
              shardFps.set(statKey, msg.fps);
              shardRs.set(statKey, msg.rsCorrectedBytes);

              if (msg.status === "cached") {
                cachedSet.add(msg.shardIndex);
                doneSet.add(msg.shardIndex);
              } else if (msg.status === "done") {
                doneSet.add(msg.shardIndex);
              }

              setVerifiedShards(doneSet.size);
              setCachedShards(cachedSet.size);
              let sumFrames = 0;
              for (const v of shardFrames.values()) sumFrames += v;
              setFramesDecoded(Math.min(sumFrames, m.shards.reduce((a, s) => a + s.frames, 0)));
              let sumTotal = 0;
              for (const s of m.shards) sumTotal += s.frames;
              setTotalFrames(sumTotal);

              let sumFps = 0;
              for (const v of shardFps.values()) sumFps += v;
              setDecodeFps(Math.round(sumFps * 10) / 10);

              let sumRs = 0;
              for (const v of shardRs.values()) sumRs += v;
              setRsRepairedBytes(sumRs);

              if (msg.status === "fetching") {
                setStatusText(`Fetching X video ${msg.shardIndex + 1}/${totalCount} from video.twimg.com...`);
              } else if (msg.status === "decoding") {
                setStatusText(
                  m.v === 2
                    ? `Decoding 4K X video (${Math.min(sumFrames, sumTotal).toLocaleString()} / ${sumTotal.toLocaleString()} frames · ${workerCount}x WebGPU)...`
                    : `Decoding X video shards (${doneSet.size}/${totalCount} verified)...`
                );
              } else if (msg.status === "cached") {
                setStatusText(`Instant OPFS cache hit (${cachedSet.size}/${totalCount})...`);
              }
            } else if (msg.type === "complete") {
              finishedWorkers++;
              if (finishedWorkers === workerCount) {
                setInstantBoot(cachedSet.size === totalCount);
                resolve();
              }
            } else if (msg.type === "error") {
              failed = true;
              reject(new Error(msg.message));
            }
          };

          worker.onerror = (err) => {
            if (failed) return;
            failed = true;
            reject(new Error(err.message || "Decoder worker crashed"));
          };

          if (isV2Parallel && wi === 0) {
            const sourcePorts = v2Channels.map((ch) => ch.port1);
            worker.postMessage(
              {
                type: "start",
                manifest: m,
                manifestKey,
                shardIndices: buckets[wi],
                saveManifest: true,
                v2WorkerIndex: 0,
                v2WorkerCount: workerCount,
                v2SourcePorts: sourcePorts,
              },
              sourcePorts
            );
          } else if (isV2Parallel) {
            const sinkPort = v2Channels[wi - 1].port2;
            worker.postMessage(
              {
                type: "start",
                manifest: m,
                manifestKey,
                shardIndices: buckets[wi],
                saveManifest: false,
                v2WorkerIndex: wi,
                v2WorkerCount: workerCount,
                v2SinkPort: sinkPort,
              },
              [sinkPort]
            );
          } else {
            worker.postMessage({
              type: "start",
              manifest: m,
              manifestKey,
              shardIndices: buckets[wi],
              saveManifest: wi === 0 && !perfExperiments.localTest,
              perfEnabled,
              runId,
              experiments: perfExperiments,
            });
            if (perfEnabled) {
              worker.postMessage({
                type: "window_state",
                ts: nowEpochMs(),
                event: "launch",
                visibilityState: document.visibilityState,
                hasFocus: document.hasFocus(),
              });
            }
          }
        }
      });

      for (const w of decoderWorkersRef.current) w.terminate();
      decoderWorkersRef.current = [];

      setPhase("loading_model");
      setModelLoadPct(0);
      setModelLoadLabel("Initializing ONNX Runtime WebGPU...");
      setStatusText(`Loading ${m.model_id} onto your WebGPU from OPFS...`);

      const infWorker = new Worker(
        new URL("../workers/inference.worker.ts", import.meta.url),
        { type: "module" }
      );
      inferenceWorkerRef.current = infWorker;

      infWorker.onmessage = (ev: MessageEvent) => {
        const d = ev.data;
        if (d.type === "status") {
          setStatusText(d.message);
        } else if (d.type === "load_progress") {
          const pct = typeof d.pct === "number" ? d.pct : 0;
          setModelLoadPct(pct);
          const loadedMb = ((d.loadedBytes || 0) / (1024 * 1024)).toFixed(0);
          const totalMb = ((d.totalBytes || 0) / (1024 * 1024)).toFixed(0);
          setModelLoadLabel(
            pct >= 99
              ? "Compiling WebGPU shaders & allocating GPU buffers..."
              : `Reading ${d.file || "weights"} from OPFS (${loadedMb} / ${totalMb} MB)...`
          );
        } else if (d.type === "warning") {
          setWarningMsg(d.message);
        } else if (d.type === "ready") {
          setDevice(d.device);
          setGpuName(d.gpuName || null);
          setIsIntegratedGpu(Boolean(d.isIntegrated));
          setOpfsFilesServed(d.opfsFilesServed || 0);
          if (d.warning) setWarningMsg(d.warning);
          setPhase("ready");
          setStatusText("Model ready — running 100% locally on your GPU.");
        } else if (d.type === "token") {
          setTokensPerSec(d.tokensPerSec || 0);
          setMessages((prev) => {
            const next = [...prev];
            if (next.length > 0 && next[next.length - 1].role === "assistant") {
              next[next.length - 1] = {
                ...next[next.length - 1],
                content: next[next.length - 1].content + d.chunk,
              };
            }
            return next;
          });
        } else if (d.type === "done") {
          setTokensPerSec(d.tokensPerSec || 0);
          setIsGenerating(false);
        } else if (d.type === "error") {
          setErrorMsg(d.message);
          setIsGenerating(false);
          if (phase !== "ready") setPhase("error");
        }
      };

      infWorker.postMessage({
        type: "load",
        manifest: m,
        manifestKey,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setPhase("error");
    }
  }, [catalogManifests, perfEnabled, perfExperiments, phase, selectedId, stopWorkers]);

  const sendMessage = useCallback(
    (text?: string) => {
      const content = (text ?? input).trim();
      if (!content || isGenerating || phase !== "ready" || !inferenceWorkerRef.current) return;
      const nextMsgs: ChatMessage[] = [
        ...messages,
        { role: "user", content },
        { role: "assistant", content: "" },
      ];
      setMessages(nextMsgs);
      setInput("");
      setIsGenerating(true);
      inferenceWorkerRef.current.postMessage({
        type: "generate",
        messages: nextMsgs.slice(0, -1),
        maxNewTokens: 320,
      });
    },
    [input, isGenerating, messages, phase]
  );

  const handleClearCache = async () => {
    stopWorkers();
    await clearAllOpfsCache();
    setPhase("idle");
    setMessages([]);
    setVerifiedShards(0);
    setCachedShards(0);
    setInstantBoot(false);
    setStatusText("OPFS browser cache cleared.");
  };

  const progressPct =
    totalFrames > 0
      ? Math.min(100, Math.round((framesDecoded / totalFrames) * 100))
      : totalShards > 0
      ? Math.min(100, Math.round((verifiedShards / totalShards) * 100))
      : 0;

  // Pause CSS animations (e.g. 60 Hz animate-pulse dots) during active decoding unless explicitly forced on via ?perf=1&ui=normal
  const disableAnimNow =
    phase === "decoding" && (!perfEnabled || perfExperiments.uiMode !== "normal");

  return (
    <div
      className="min-h-screen bg-[#FAF8F4] text-[#14171F] flex flex-col"
      data-decoding-noanim={disableAnimNow ? "true" : undefined}
    >
      {/* Compact Top Navigation Bar (solid bg avoids GPU backdrop-blur repaints during decode) */}
      <header className="sticky top-0 z-30 border-b border-[#E5E0D5] bg-[#FAF8F4]">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#14171F] text-white">
              <XMarkIcon className="h-4 w-4" />
            </div>
            <div className="flex items-baseline gap-2">
              <span className="font-bold tracking-tight text-base">VideoShardsLLM</span>
              <span className="hidden sm:inline-block rounded-full bg-[#ECFDF5] border border-[#059669]/25 px-2 py-0.5 text-[11px] font-medium text-[#059669]">
                Zero Model Servers · Local WebGPU
              </span>
            </div>
          </div>

          <nav className="flex items-center gap-2 text-xs font-medium">
            <a
              href="/gallery"
              className="rounded-lg border border-[#E5E0D5] bg-white px-2.5 py-1.5 text-[#374151] hover:border-[#7C3AED]/50 hover:text-[#7C3AED] transition"
            >
              Static Gallery
            </a>
            <a
              href="https://www.alphaxiv.org/abs/2612.videoshardsllm"
              target="_blank"
              rel="noreferrer"
              className="rounded-lg border border-[#E5E0D5] bg-white px-2.5 py-1.5 text-[#374151] hover:border-[#2563EB]/50 hover:text-[#2563EB] transition"
            >
              Paper (alphaXiv)
            </a>
            <a
              href="https://github.com/berkbyte/VideoShardsLLM"
              target="_blank"
              rel="noreferrer"
              className="rounded-lg border border-[#E5E0D5] bg-white px-2.5 py-1.5 text-[#374151] hover:border-[#14171F]/50 hover:text-[#14171F] transition"
            >
              GitHub
            </a>
            <a
              href="https://x.com/besiktaspokemon"
              target="_blank"
              rel="noreferrer"
              className="rounded-lg bg-[#14171F] px-2.5 py-1.5 text-white hover:bg-[#2563EB] transition"
            >
              @besiktaspokemon
            </a>
          </nav>
        </div>
      </header>

      {/* Main Single-Screen Studio */}
      <main className="mx-auto grid w-full max-w-7xl flex-1 grid-cols-1 gap-5 p-4 sm:p-6 lg:grid-cols-12">
        {/* LEFT COLUMN: Model Picker + Live X Video Source Proof */}
        <section className="flex flex-col gap-4 lg:col-span-5">
          {/* Model Selector */}
          <div className="rounded-2xl border border-[#E5E0D5] bg-white p-4 shadow-sm">
            <div className="mb-3 flex items-center justify-between">
              <h1 className="text-sm font-bold uppercase tracking-wider text-[#6B7280]">
                1. Choose AI Model Stored on X
              </h1>
              <span className="text-[11px] text-[#6B7280]">100% Bit-Exact SHA-256</span>
            </div>

            <div className="grid grid-cols-1 gap-2.5">
              {MODEL_CATALOG.map((item) => {
                const m = catalogManifests[item.id];
                const live = Boolean(m && m.shards?.[0]?.url);
                const active = selectedId === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelectModel(item.id)}
                    className={`group text-left rounded-xl border p-3.5 transition ${
                      active
                        ? "border-[#2563EB] bg-[#EFF6FF]/60 ring-2 ring-[#2563EB]/20"
                        : "border-[#E5E0D5] bg-[#FAF8F4]/60 hover:border-[#2563EB]/40"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-bold text-[#14171F] text-sm">{item.name}</span>
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                            live
                              ? "bg-[#ECFDF5] text-[#059669] border border-[#059669]/25"
                              : "bg-[#FFF7ED] text-[#C2410C] border border-[#FB923C]/30"
                          }`}
                        >
                          <span
                            className={`h-1.5 w-1.5 rounded-full ${
                              live ? "bg-[#059669] animate-pulse" : "bg-[#EA580C]"
                            }`}
                          />
                          {live ? item.badge : "4K Upload Pending"}
                        </span>
                      </div>
                    </div>
                    <p className="mt-1 text-xs text-[#4B5563]">{item.specLine}</p>
                    <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px] text-[#6B7280]">
                      <span className="rounded bg-white border border-[#E5E0D5] px-1.5 py-0.5 font-mono">
                        {item.codecLabel}
                      </span>
                      <span className="font-medium text-[#374151]">{item.vramLabel}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* LIVE X POST & VIDEO SOURCE PROOF CARD */}
          <div className="rounded-2xl border border-[#E5E0D5] bg-white p-4 shadow-sm flex flex-col gap-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <div className="flex h-7 w-7 items-center justify-center rounded-full bg-[#14171F] text-white">
                  <XMarkIcon className="h-3.5 w-3.5" />
                </div>
                <div>
                  <div className="text-xs font-bold text-[#14171F]">
                    Live X Video Source
                  </div>
                  <div className="text-[11px] text-[#6B7280]">
                    {selectedModel.tweetHandle} · video.twimg.com
                  </div>
                </div>
              </div>
              <a
                href={selectedModel.defaultTweetUrl}
                target="_blank"
                rel="noreferrer"
                className="rounded-lg border border-[#E5E0D5] bg-[#FAF8F4] px-2.5 py-1 text-xs font-semibold text-[#14171F] hover:border-[#2563EB] hover:text-[#2563EB] transition"
              >
                View Post on X ↗
              </a>
            </div>

            <p className="text-xs leading-relaxed text-[#374151]">
              {selectedModel.tweetSummary}
            </p>

            {/* Zero-GPU Lightweight Encoded Frame Preview (no <video> decode overhead!) */}
            <a
              href={selectedModel.defaultTweetUrl}
              target="_blank"
              rel="noreferrer"
              className="group relative block overflow-hidden rounded-xl border border-[#14171F]/15 bg-[#0F1117] aspect-video"
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={selectedModel.previewGif}
                alt={`${selectedModel.name} real encoded video frame`}
                style={{ imageRendering: "pixelated" }}
                className="h-full w-full object-cover opacity-90 group-hover:opacity-100 transition"
              />
              <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 via-black/40 to-transparent p-2.5 flex items-center justify-between text-[11px] text-white">
                <span className="inline-flex items-center gap-1.5 font-mono">
                  <span
                    className={`h-2 w-2 rounded-full bg-[#10B981] ${phase === "decoding" ? "" : "animate-pulse"}`}
                  />
                  {activeManifest?.v === 2
                    ? "4K PAM-8 SIGNAL · 3840×2160"
                    : `1080P LUMA SHARD #${activeShardIdx + 1}/${activeManifest?.shards.length || 28}`}
                </span>
                <span className="rounded bg-white/15 px-1.5 py-0.5 font-mono text-[10px]">
                  Open Live X Video ↗
                </span>
              </div>
            </a>
            <div className="flex items-center justify-between text-[11px] text-[#6B7280]">
              <span>Zero-GPU preview (100% GPU reserved for decode &amp; inference)</span>
              <a href="/gallery" className="font-semibold text-[#2563EB] hover:underline">
                Static Gallery →
              </a>
            </div>

            <div className="grid grid-cols-3 gap-2 text-center text-[11px]">
              <div className="rounded-lg bg-[#FAF8F4] border border-[#E5E0D5] p-2">
                <div className="text-[#6B7280]">Model Servers</div>
                <div className="font-bold text-[#059669]">0 (X Only)</div>
              </div>
              <div className="rounded-lg bg-[#FAF8F4] border border-[#E5E0D5] p-2">
                <div className="text-[#6B7280]">Verification</div>
                <div className="font-bold text-[#2563EB]">SHA-256</div>
              </div>
              <div className="rounded-lg bg-[#FAF8F4] border border-[#E5E0D5] p-2">
                <div className="text-[#6B7280]">Local Cache</div>
                <div className="font-bold text-[#7C3AED]">OPFS Instant</div>
              </div>
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: Launch Console -> Live Decoder -> Local WebGPU Chat */}
        <section className="flex flex-col rounded-2xl border border-[#E5E0D5] bg-white shadow-sm overflow-hidden lg:col-span-7 min-h-[540px]">
          {/* Console Header */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E0D5] bg-[#FAF8F4]/70 px-4 py-3">
            <div className="flex items-center gap-2">
              <span className="text-sm font-bold text-[#14171F]">
                2. {selectedModel.name} — Browser GPU Runtime
              </span>
              {device && (
                <span className="rounded-full bg-[#F5F3FF] border border-[#7C3AED]/25 px-2 py-0.5 text-[11px] font-semibold text-[#7C3AED] max-w-[220px] truncate">
                  {device === "webgpu" && gpuName ? `WebGPU · ${gpuName}` : device.toUpperCase()}
                </span>
              )}
              {tokensPerSec > 0 && phase === "ready" && (
                <span className="rounded-full bg-[#ECFDF5] border border-[#059669]/25 px-2 py-0.5 text-[11px] font-mono font-semibold text-[#059669]">
                  {tokensPerSec} tok/s
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              {phase !== "idle" && (
                <button
                  type="button"
                  onClick={handleClearCache}
                  className="rounded-lg border border-[#E5E0D5] bg-white px-2.5 py-1 text-[11px] font-medium text-[#6B7280] hover:border-[#EF4444]/40 hover:text-[#DC2626] transition"
                >
                  Clear OPFS Cache
                </button>
              )}
            </div>
          </div>

          {/* IDLE LAUNCH VIEW */}
          {phase === "idle" && (
            <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
              <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-[#2563EB]/25 bg-[#EFF6FF] px-3 py-1 text-xs font-semibold text-[#2563EB]">
                Zero Downloads · Streams Directly From X Video → Your GPU
              </div>
              <h2 className="max-w-lg text-2xl font-extrabold tracking-tight text-[#14171F]">
                Launch {selectedModel.name} straight from the X video on the left
              </h2>
              <p className="mt-2 max-w-md text-sm text-[#4B5563]">
                Your browser decodes the H.264 video frames via hardware WebCodecs, repairs &amp; verifies every byte with SHA-256 into OPFS, and runs the AI locally on WebGPU.
              </p>

              <button
                type="button"
                disabled={!isModelLive}
                onClick={launchModel}
                className={`mt-6 inline-flex items-center gap-2 rounded-xl px-6 py-3.5 text-sm font-bold text-white shadow-md transition ${
                  isModelLive
                    ? "bg-[#2563EB] hover:bg-[#1D4ED8] active:scale-[0.99]"
                    : "bg-[#9CA3AF] cursor-not-allowed"
                }`}
              >
                {isModelLive
                  ? `Launch ${selectedModel.name} from X Video`
                  : "4K X Video Upload Pending — Switch to Qwen3-1.7B (Live)"}
              </button>

              {/* Compact 4-Step Pipeline Strip */}
              <div className="mt-8 grid w-full max-w-xl grid-cols-2 gap-2 sm:grid-cols-4 text-left text-[11px]">
                {[
                  { n: "01", t: "X Video CDN", d: "video.twimg.com" },
                  { n: "02", t: "WebCodecs", d: "Hardware H.264" },
                  { n: "03", t: "FEC + SHA-256", d: "Bit-exact repair" },
                  { n: "04", t: "WebGPU Chat", d: "Local OPFS boot" },
                ].map((s) => (
                  <div key={s.n} className="rounded-xl border border-[#E5E0D5] bg-[#FAF8F4] p-2.5">
                    <div className="font-mono text-[10px] font-bold text-[#2563EB]">{s.n}</div>
                    <div className="font-bold text-[#14171F]">{s.t}</div>
                    <div className="text-[#6B7280]">{s.d}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* DECODING / LOADING VIEW */}
          {(phase === "decoding" || phase === "loading_model" || phase === "fetching_manifest") && (
            <div className="flex flex-1 flex-col items-center justify-center p-6">
              <div className="w-full max-w-lg rounded-2xl border border-[#E5E0D5] bg-[#FAF8F4] p-5">
                <div className="flex items-center justify-between text-xs font-semibold">
                  <span className="text-[#2563EB]">{statusText}</span>
                  <span className="font-mono text-[#14171F]">{progressPct}%</span>
                </div>
                <div className="mt-2.5 h-3 w-full overflow-hidden rounded-full bg-[#E5E0D5]">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-[#2563EB] to-[#059669]"
                    style={{ width: `${Math.max(4, progressPct)}%` }}
                  />
                </div>

                {phase === "loading_model" && (
                  <div className="mt-3.5 rounded-xl border border-[#7C3AED]/25 bg-white p-3">
                    <div className="flex items-center justify-between text-[11px] font-semibold">
                      <span className="text-[#7C3AED] truncate pr-2">
                        2. {modelLoadLabel || "Loading weights from OPFS → WebGPU..."}
                      </span>
                      <span className="font-mono text-[#14171F] shrink-0">
                        {modelLoadPct}%
                      </span>
                    </div>
                    <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-[#EDE9FE]">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-[#7C3AED] to-[#2563EB]"
                        style={{ width: `${Math.max(4, modelLoadPct)}%` }}
                      />
                    </div>
                  </div>
                )}

                <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4 text-xs">
                  <div className="rounded-lg bg-white border border-[#E5E0D5] p-2.5">
                    <div className="text-[10px] text-[#6B7280]">Verified Shards</div>
                    <div className="font-mono font-bold">
                      {verifiedShards}/{totalShards || 1}
                    </div>
                  </div>
                  <div className="rounded-lg bg-white border border-[#E5E0D5] p-2.5">
                    <div className="text-[10px] text-[#6B7280]">Decode Speed</div>
                    <div className="font-mono font-bold text-[#059669]">
                      {decodeFps > 0
                        ? `${decodeFps} fps · ${((decodeFps * (activeManifest?.v === 2 ? 124.6 : 3.0)) / 1024).toFixed(2)} MB/s`
                        : instantBoot
                          ? "OPFS"
                          : "..."}
                    </div>
                  </div>
                  <div className="rounded-lg bg-white border border-[#E5E0D5] p-2.5">
                    <div className="text-[10px] text-[#6B7280]">FEC Repaired</div>
                    <div className="font-mono font-bold">{rsRepairedBytes.toLocaleString()} B</div>
                  </div>
                  <div className="rounded-lg bg-white border border-[#E5E0D5] p-2.5">
                    <div className="text-[10px] text-[#6B7280]">Backend</div>
                    <div className="font-mono font-bold uppercase text-[#7C3AED]">
                      {decodeBackend === "webgpu" && decodeGpuLabel
                        ? `WebGPU · ${decodeGpuLabel}`
                        : decodeBackend || (activeManifest?.v === 2 ? "QC-LDPC" : "WebGPU")}
                    </div>
                  </div>
                </div>

                {timingNote && (
                  <div className="mt-2.5 truncate rounded-lg bg-white border border-[#E5E0D5] px-3 py-1.5 font-mono text-[10px] text-[#4B5563]">
                    {timingNote}
                  </div>
                )}

                {lastSha256 && (
                  <div className="mt-3 truncate rounded-lg bg-white border border-[#059669]/25 px-3 py-1.5 font-mono text-[11px] text-[#059669]">
                    ✓ SHA-256 verified: {lastSha256}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ERROR VIEW */}
          {phase === "error" && (
            <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
              <div className="max-w-md rounded-2xl border border-[#FCA5A5] bg-[#FEF2F2] p-5">
                <div className="text-sm font-bold text-[#B91C1C]">Runtime Error</div>
                <p className="mt-1.5 text-xs text-[#7F1D1D] break-words">{errorMsg}</p>
                <button
                  type="button"
                  onClick={() => setPhase("idle")}
                  className="mt-4 rounded-lg bg-[#14171F] px-4 py-2 text-xs font-semibold text-white hover:bg-[#2563EB]"
                >
                  Back to Model Selector
                </button>
              </div>
            </div>
          )}

          {/* READY CHAT VIEW */}
          {phase === "ready" && (
            <div className="flex flex-1 flex-col overflow-hidden">
              {warningMsg && (
                <div className="border-b border-[#FDE68A] bg-[#FFFBEB] px-4 py-2 text-xs text-[#92400E]">
                  {warningMsg}
                </div>
              )}
              {device === "webgpu" && isIntegratedGpu && (
                <div className="border-b border-[#BFDBFE] bg-[#EFF6FF] px-4 py-2 text-[11px] text-[#1E40AF]">
                  Running on integrated GPU ({gpuName || "iGPU"}). On a dual-GPU Windows laptop, set Chrome/Edge to{" "}
                  <strong>High Performance</strong> in <em>Windows Settings → System → Display → Graphics</em> to unlock your discrete GPU (4–5× faster tok/s).
                </div>
              )}

              <div className="flex-1 overflow-y-auto p-4 space-y-3">
                {messages.length === 0 ? (
                  <div className="flex h-full flex-col items-center justify-center text-center py-8">
                    <div className="mb-2 rounded-full bg-[#ECFDF5] border border-[#059669]/25 px-3 py-1 text-xs font-semibold text-[#059669]">
                      ✓ {opfsFilesServed} model files served from OPFS · 0 Hugging Face requests
                    </div>
                    <p className="text-sm font-semibold text-[#14171F]">
                      {selectedModel.name} is live on your {device?.toUpperCase()}!
                    </p>
                    <div className="mt-4 flex flex-wrap justify-center gap-2">
                      {STARTER_PROMPTS.map((p) => (
                        <button
                          key={p}
                          type="button"
                          onClick={() => sendMessage(p)}
                          className="rounded-xl border border-[#E5E0D5] bg-[#FAF8F4] px-3 py-2 text-xs text-[#374151] hover:border-[#2563EB] hover:text-[#2563EB] transition"
                        >
                          {p}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  messages.map((m, i) => (
                    <div
                      key={i}
                      className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
                    >
                      <div
                        className={`max-w-[85%] whitespace-pre-wrap rounded-2xl px-4 py-2.5 text-sm leading-relaxed ${
                          m.role === "user"
                            ? "bg-[#2563EB] text-white"
                            : "border border-[#E5E0D5] bg-[#FAF8F4] text-[#14171F]"
                        }`}
                      >
                        {m.content || (isGenerating && i === messages.length - 1 ? "…" : "")}
                      </div>
                    </div>
                  ))
                )}
                <div ref={chatEndRef} />
              </div>

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  sendMessage();
                }}
                className="border-t border-[#E5E0D5] bg-[#FAF8F4]/70 p-3 flex items-center gap-2"
              >
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder={`Ask ${selectedModel.name} anything (100% local on your GPU)...`}
                  disabled={isGenerating}
                  className="flex-1 rounded-xl border border-[#E5E0D5] bg-white px-3.5 py-2.5 text-sm outline-none focus:border-[#2563EB]"
                />
                <button
                  type="submit"
                  disabled={isGenerating || !input.trim()}
                  className="rounded-xl bg-[#2563EB] px-4 py-2.5 text-sm font-bold text-white hover:bg-[#1D4ED8] disabled:opacity-50 transition"
                >
                  {isGenerating ? "…" : "Send"}
                </button>
              </form>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
