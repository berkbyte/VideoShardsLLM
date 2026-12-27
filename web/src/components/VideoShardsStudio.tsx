"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { XMarkIcon } from "@/components/ArtVectors";
import { ChatWorkspace } from "@/components/ChatWorkspace";
import { DecodeSignalVisualizer } from "@/components/DecodeSignalVisualizer";
import { SiteHeader } from "@/components/SiteHeader";
import { clearAllOpfsCache, getManifestKey } from "@/lib/opfs";
import type {
  ChatAttachment,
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

type ModelId = "deepseek" | "v2" | "gemma4" | "prod";
type AppPhase = "idle" | "fetching_manifest" | "decoding" | "loading_model" | "ready" | "error";

interface ModelCatalogItem {
  id: ModelId;
  name: string;
  /** Category 1 (uniform across all models): Codec & video stream format */
  formatBadge: string;
  /** Category 2 (uniform across all models): Vendor & modality */
  modalityBadge: string;
  supportsVision: boolean;
  supportsAudio: boolean;
  codecLabel: string;
  specLine: string;
  vramLabel: string;
  manifestUrl: string;
  defaultTweetUrl: string;
  tweetHandle: string;
  tweetSummary: string;
  previewGif: string;
  starterPrompts: string[];
}

interface ModelSession {
  phase: AppPhase;
  errorMsg: string | null;
  warningMsg: string | null;
  statusText: string;
  activeShardIdx: number;
  totalShards: number;
  framesDecoded: number;
  totalFrames: number;
  decodeFps: number;
  decodeBackend: "webgpu" | "cpu" | null;
  decodeGpuLabel: string | null;
  rsRepairedBytes: number;
  verifiedShards: number;
  cachedShards: number;
  lastSha256: string | null;
  timingNote: string | null;
  instantBoot: boolean;
  device: "webgpu" | "wasm" | null;
  gpuName: string | null;
  isIntegratedGpu: boolean;
  opfsFilesServed: number;
  modelLoadPct: number;
  modelLoadLabel: string;
  messages: ChatMessage[];
  isGenerating: boolean;
  tokensPerSec: number;
}

function createInitialSession(): ModelSession {
  return {
    phase: "idle",
    errorMsg: null,
    warningMsg: null,
    statusText: "Ready to stream model weights from X.",
    activeShardIdx: 0,
    totalShards: 0,
    framesDecoded: 0,
    totalFrames: 0,
    decodeFps: 0,
    decodeBackend: null,
    decodeGpuLabel: null,
    rsRepairedBytes: 0,
    verifiedShards: 0,
    cachedShards: 0,
    lastSha256: null,
    timingNote: null,
    instantBoot: false,
    device: null,
    gpuName: null,
    isIntegratedGpu: false,
    opfsFilesServed: 0,
    modelLoadPct: 0,
    modelLoadLabel: "",
    messages: [],
    isGenerating: false,
    tokensPerSec: 0,
  };
}

const MODEL_CATALOG: ModelCatalogItem[] = [
  {
    id: "deepseek",
    name: "DeepSeek-R1-Distill-1.5B",
    formatBadge: "v2 · 4K · 1 Video",
    modalityBadge: "DeepSeek · Reasoning",
    supportsVision: false,
    supportsAudio: false,
    codecLabel: "4K 4×4 PAM-8 + Z=64 QC-IRA-LDPC + VS2Z",
    specLine: "1.28 GiB · q4f16 · 1 Single 24m 4K X Video · 8,874 frames",
    vramLabel: "~1.8 GB VRAM",
    manifestUrl: "/deepseek/manifest.json",
    defaultTweetUrl: "https://x.com/besiktaspokemon/status/2137033076475666612",
    tweetHandle: "@besiktaspokemon",
    tweetSummary:
      "Community-voted DeepSeek-R1-Distill-Qwen-1.5B reasoning model (<think> chain-of-thought) stored losslessly inside ONE 24-minute 4K X video and executed locally on WebGPU.",
    previewGif: "/previews/deepseek-4k.jpg",
    starterPrompts: [
      "Solve step-by-step: If 3x + 7 = 28, what is x^2 - 4?",
      "How are your weights streamed out of an X video?",
      "Write a fast Python function to check if a number is prime.",
    ],
  },
  {
    id: "gemma4",
    name: "Gemma 4 E2B Instruct",
    formatBadge: "v2 · 4K · 1 Video",
    modalityBadge: "Google · Vision + Audio",
    supportsVision: true,
    supportsAudio: true,
    codecLabel: "4K 4×4 PAM-8 + Z=64 QC-IRA-LDPC + VS2Z",
    specLine: "2.42 GiB QAT · q2f16 · 1 Single 47m 4K X Video · 17,064 frames",
    vramLabel: "~2.9 GB VRAM",
    manifestUrl: "/gemma4/manifest.json",
    defaultTweetUrl: "https://x.com/besiktaspokemon/status/2135858378761273791",
    tweetHandle: "@besiktaspokemon",
    tweetSummary:
      "Google's multimodal Gemma 4 E2B Instruct (QAT) stored losslessly inside ONE 47-minute 4K X video and executed live on WebGPU via Transformers.js v4.",
    previewGif: "/previews/gemma4-4k.jpg",
    starterPrompts: [
      "How are your weights streamed out of an X video?",
      "Write a clean Python script to compute SHA-256 of a file.",
      "Explain WebGPU + OPFS in two crisp sentences.",
    ],
  },
  {
    id: "v2",
    name: "Qwen3-4B-Instruct",
    formatBadge: "v2 · 4K · 1 Video",
    modalityBadge: "Alibaba · Text",
    supportsVision: false,
    supportsAudio: false,
    codecLabel: "4K 4×4 PAM-8 + Z=64 QC-IRA-LDPC + VS2Z",
    specLine: "4B params · q4f16 · 1 Single 52m 4K X Video · 19,008 frames",
    vramLabel: "~3.5 GB VRAM",
    manifestUrl: "/v2/manifest.json",
    defaultTweetUrl: "https://x.com/besiktaspokemon/status/2135162400349262301",
    tweetHandle: "@besiktaspokemon",
    tweetSummary:
      "Entire 4-billion-parameter Qwen3-4B-Instruct stored inside ONE 52-minute 4K X video (3840×2160 @ 6 fps, 25× fewer frames than v1).",
    previewGif: "/previews/v2-4k.jpg",
    starterPrompts: [
      "How are your weights streamed out of an X video?",
      "Write a fast TypeScript binary search in 10 lines.",
      "Explain WebGPU in two short sentences.",
    ],
  },
  {
    id: "prod",
    name: "Qwen3-1.7B",
    formatBadge: "v1 · 1080p · 28 Videos",
    modalityBadge: "Alibaba · Text",
    supportsVision: false,
    supportsAudio: false,
    codecLabel: "1080p 8×8 Luma + WebGPU Shader + RS(255,204)",
    specLine: "1.7B params · q4f16 · 28 X Video Replies · 1920×1080",
    vramLabel: "~1.9 GB VRAM",
    manifestUrl: "/prod/manifest.json",
    defaultTweetUrl: "https://x.com/besiktaspokemon/status/2134327925553971459",
    tweetHandle: "@besiktaspokemon",
    tweetSummary:
      "Original proof-of-concept: 1.7B Qwen3 stored across 28 1080p H.264 X video replies — 100% bit-exact SHA-256 recovery.",
    previewGif: "/previews/v1-1080p.jpg",
    starterPrompts: [
      "How are your weights streamed out of an X video thread?",
      "Write a 10-line JavaScript debounce helper.",
      "Explain Reed-Solomon error correction simply.",
    ],
  },
];

function computeProgressPct(s: ModelSession): number {
  if (s.totalFrames > 0) {
    return Math.min(100, Math.round((s.framesDecoded / s.totalFrames) * 100));
  }
  if (s.totalShards > 0) {
    return Math.min(100, Math.round((s.verifiedShards / s.totalShards) * 100));
  }
  return 0;
}

export function VideoShardsStudio() {
  const [selectedId, setSelectedId] = useState<ModelId>("gemma4");
  const [catalogManifests, setCatalogManifests] = useState<Record<string, XManifest | null>>({});

  // Persistent per-model sessions — switching models NEVER kills or resets a running decode/load/chat!
  const [sessions, setSessions] = useState<Record<ModelId, ModelSession>>(() => ({
    deepseek: createInitialSession(),
    gemma4: createInitialSession(),
    v2: createInitialSession(),
    prod: createInitialSession(),
  }));

  const decoderWorkersMapRef = useRef<Map<ModelId, Worker[]>>(new Map());
  const inferenceWorkerMapRef = useRef<Map<ModelId, Worker>>(new Map());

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
  const lastUiPaintMsMapRef = useRef<Map<ModelId, number>>(new Map());

  const updateSession = useCallback(
    (modelId: ModelId, patch: Partial<ModelSession> | ((prev: ModelSession) => ModelSession)) => {
      setSessions((prev) => {
        const cur = prev[modelId];
        const next = typeof patch === "function" ? patch(cur) : { ...cur, ...patch };
        return { ...prev, [modelId]: next };
      });
    },
    []
  );

  const stopWorkersForModel = useCallback((modelId: ModelId) => {
    const decs = decoderWorkersMapRef.current.get(modelId);
    if (decs) {
      for (const w of decs) w.terminate();
      decoderWorkersMapRef.current.delete(modelId);
    }
    const inf = inferenceWorkerMapRef.current.get(modelId);
    if (inf) {
      inf.terminate();
      inferenceWorkerMapRef.current.delete(modelId);
    }
  }, []);

  const stopAllWorkers = useCallback(() => {
    for (const decs of decoderWorkersMapRef.current.values()) {
      for (const w of decs) w.terminate();
    }
    decoderWorkersMapRef.current.clear();
    for (const inf of inferenceWorkerMapRef.current.values()) {
      inf.terminate();
    }
    inferenceWorkerMapRef.current.clear();
  }, []);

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
      for (const decs of decoderWorkersMapRef.current.values()) {
        for (const w of decs) {
          w.postMessage({
            type: "window_state",
            ts: rec.ts,
            event: rec.event,
            visibilityState: rec.visibilityState,
            hasFocus: rec.hasFocus,
          });
        }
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

  // Preload all manifests
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const results: Record<string, XManifest | null> = {};
      for (const item of MODEL_CATALOG) {
        const url = item.id === "v2" && customV2ManifestUrl ? customV2ManifestUrl : item.manifestUrl;
        try {
          const r = await fetch(url);
          results[item.id] = r.ok ? ((await r.json()) as XManifest) : null;
        } catch {
          results[item.id] = null;
        }
      }
      if (!cancelled) {
        setCatalogManifests(results);
        if (results.gemma4?.shards?.[0]?.url) {
          setSelectedId("gemma4");
        } else if (results.v2?.shards?.[0]?.url) {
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
    return () => {
      stopAllWorkers();
    };
  }, [stopAllWorkers]);

  const selectedModel = MODEL_CATALOG.find((m) => m.id === selectedId) || MODEL_CATALOG[0];
  const activeManifest = catalogManifests[selectedId] || null;
  const isModelLive = Boolean(activeManifest && activeManifest.shards?.[0]?.url);
  const currentSession = sessions[selectedId];

  // Non-destructive model switch! Keeps all running workers & sessions intact.
  const handleSelectModel = (id: ModelId) => {
    setSelectedId(id);
  };

  const launchModel = useCallback(
    async (targetId: ModelId) => {
      const m = catalogManifests[targetId];
      if (!m || !m.shards?.[0]?.url) {
        updateSession(targetId, {
          errorMsg: "This model's X video URL is not linked yet.",
          phase: "error",
        });
        return;
      }

      stopWorkersForModel(targetId);
      updateSession(targetId, {
        ...createInitialSession(),
        phase: "decoding",
        statusText:
          m.v === 2
            ? "Streaming single 4K X video via WebCodecs + QC-IRA-LDPC..."
            : "Streaming 28 X video shards via WebCodecs + WebGPU...",
        totalShards: m.shards.length,
        totalFrames: m.shards.reduce((acc, s) => acc + s.frames, 0),
      });

      const baseManifestKey = getManifestKey(m);
      const manifestKey = perfExperiments.localTest ? `perf_test_${baseManifestKey}` : baseManifestKey;
      const runId = `run_${Date.now().toString(36)}`;
      perfRunIdRef.current = runId;
      if (perfEnabled) {
        perfSbRecordsRef.current = [];
      }
      lastUiPaintMsMapRef.current.set(targetId, 0);

      const totalCount = m.shards.length;
      const workerCount = m.v === 2 ? 1 : Math.min(4, Math.max(1, totalCount));
      const buckets: number[][] = Array.from({ length: workerCount }, () => []);
      for (let idx = 0; idx < totalCount; idx++) {
        buckets[idx % workerCount].push(idx);
      }

      const doneSet = new Set<number>();
      const cachedSet = new Set<number>();
      const shardFrames = new Map<string, number>();
      const shardFps = new Map<string, number>();
      const shardRs = new Map<string, number>();
      const totalManifestFrames = m.shards.reduce((a, s) => a + s.frames, 0);

      const spawnedDecoders: Worker[] = [];
      decoderWorkersMapRef.current.set(targetId, spawnedDecoders);

      try {
        await new Promise<void>((resolve, reject) => {
          let finishedWorkers = 0;
          let failed = false;

          for (let wi = 0; wi < workerCount; wi++) {
            const worker = new Worker(
              new URL("../workers/decoder.worker.ts", import.meta.url),
              { type: "module" }
            );
            spawnedDecoders.push(worker);

            worker.onmessage = (ev: MessageEvent<DecoderWorkerOutMessage>) => {
              if (failed) return;
              const msg = ev.data;
              if (msg.type === "progress") {
                if (perfEnabled && msg.perfRecord) {
                  const arr = perfSbRecordsRef.current;
                  arr.push(msg.perfRecord);
                  if (arr.length > MAX_PERF_RECORDS) arr.shift();
                }

                const nowMs = performance.now();
                const lastPaint = lastUiPaintMsMapRef.current.get(targetId) ?? 0;
                const isTerminalStatus =
                  msg.status === "cached" || msg.status === "done" || msg.status === "fetching";
                const uiInterval = perfEnabled
                  ? perfExperiments.uiMode === "minimal"
                    ? 2000
                    : 750
                  : 200;
                if (!isTerminalStatus && nowMs - lastPaint < uiInterval) {
                  return;
                }
                lastUiPaintMsMapRef.current.set(targetId, nowMs);

                const statKey = String(msg.shardIndex);
                shardFrames.set(statKey, msg.framesDecoded);
                shardFps.set(statKey, msg.fps);
                shardRs.set(statKey, msg.rsCorrectedBytes);

                if (msg.status === "cached") {
                  cachedSet.add(msg.shardIndex);
                  doneSet.add(msg.shardIndex);
                } else if (msg.status === "done") {
                  doneSet.add(msg.shardIndex);
                }

                let sumFrames = 0;
                for (const v of shardFrames.values()) sumFrames += v;
                let sumFps = 0;
                for (const v of shardFps.values()) sumFps += v;
                let sumRs = 0;
                for (const v of shardRs.values()) sumRs += v;

                const clampedFrames = Math.min(sumFrames, totalManifestFrames);
                let nextStatus = "";
                if (msg.status === "fetching") {
                  nextStatus = `Fetching X video ${msg.shardIndex + 1}/${totalCount} from video.twimg.com...`;
                } else if (msg.status === "decoding") {
                  nextStatus =
                    m.v === 2
                      ? `Decoding 4K X video (${clampedFrames.toLocaleString()} / ${totalManifestFrames.toLocaleString()} frames · ${workerCount}x WebGPU)...`
                      : `Decoding X video shards (${doneSet.size}/${totalCount} verified)...`;
                } else if (msg.status === "cached") {
                  nextStatus = `Instant OPFS cache hit (${cachedSet.size}/${totalCount})...`;
                }

                updateSession(targetId, (prev) => ({
                  ...prev,
                  activeShardIdx: msg.shardIndex,
                  decodeBackend: msg.decodeBackend ?? prev.decodeBackend,
                  decodeGpuLabel: msg.decodeGpuLabel ?? prev.decodeGpuLabel,
                  lastSha256: msg.lastShardSha256 ?? prev.lastSha256,
                  timingNote: msg.timingNote ?? prev.timingNote,
                  verifiedShards: doneSet.size,
                  cachedShards: cachedSet.size,
                  framesDecoded: clampedFrames,
                  totalFrames: totalManifestFrames,
                  decodeFps: Math.round(sumFps * 10) / 10,
                  rsRepairedBytes: sumRs,
                  statusText: nextStatus || prev.statusText,
                }));
              } else if (msg.type === "complete") {
                finishedWorkers++;
                if (finishedWorkers === workerCount) {
                  updateSession(targetId, {
                    instantBoot: cachedSet.size === totalCount,
                    framesDecoded: totalManifestFrames,
                  });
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
        });

        // Terminate only this model's decoder workers before starting its inference worker
        for (const w of spawnedDecoders) w.terminate();
        decoderWorkersMapRef.current.delete(targetId);

        updateSession(targetId, {
          phase: "loading_model",
          modelLoadPct: 0,
          modelLoadLabel: "Initializing ONNX Runtime WebGPU...",
          statusText: `Loading ${m.model_id} onto your WebGPU from OPFS...`,
        });

        const infWorker = new Worker(
          new URL("../workers/inference.worker.ts", import.meta.url),
          { type: "module" }
        );
        inferenceWorkerMapRef.current.set(targetId, infWorker);

        infWorker.onmessage = (ev: MessageEvent) => {
          const d = ev.data;
          if (d.type === "status") {
            updateSession(targetId, { statusText: d.message });
          } else if (d.type === "load_progress") {
            const pct = typeof d.pct === "number" ? d.pct : 0;
            const loadedMb = ((d.loadedBytes || 0) / (1024 * 1024)).toFixed(0);
            const totalMb = ((d.totalBytes || 0) / (1024 * 1024)).toFixed(0);
            updateSession(targetId, {
              modelLoadPct: pct,
              modelLoadLabel:
                pct >= 99
                  ? "Compiling WebGPU shaders & allocating GPU buffers..."
                  : `Reading ${d.file || "weights"} from OPFS (${loadedMb} / ${totalMb} MB)...`,
            });
          } else if (d.type === "warning") {
            updateSession(targetId, { warningMsg: d.message });
          } else if (d.type === "ready") {
            updateSession(targetId, (prev) => ({
              ...prev,
              device: d.device,
              gpuName: d.gpuName || null,
              isIntegratedGpu: Boolean(d.isIntegrated),
              opfsFilesServed: d.opfsFilesServed || 0,
              warningMsg: d.warning || prev.warningMsg,
              phase: "ready",
              modelLoadPct: 100,
              statusText: "Model ready — running 100% locally on your GPU.",
            }));
          } else if (d.type === "token") {
            updateSession(targetId, (prev) => {
              const nextMsgs = [...prev.messages];
              if (nextMsgs.length > 0 && nextMsgs[nextMsgs.length - 1].role === "assistant") {
                nextMsgs[nextMsgs.length - 1] = {
                  ...nextMsgs[nextMsgs.length - 1],
                  content: nextMsgs[nextMsgs.length - 1].content + d.chunk,
                };
              }
              return {
                ...prev,
                tokensPerSec: d.tokensPerSec || prev.tokensPerSec,
                messages: nextMsgs,
              };
            });
          } else if (d.type === "done") {
            updateSession(targetId, {
              tokensPerSec: d.tokensPerSec || 0,
              isGenerating: false,
            });
          } else if (d.type === "error") {
            updateSession(targetId, (prev) => ({
              ...prev,
              errorMsg: d.message,
              isGenerating: false,
              phase: prev.phase === "ready" ? "ready" : "error",
              warningMsg: prev.phase === "ready" ? `Generation error: ${d.message}` : prev.warningMsg,
            }));
          }
        };

        infWorker.postMessage({
          type: "load",
          manifest: m,
          manifestKey,
        });
      } catch (err) {
        for (const w of spawnedDecoders) w.terminate();
        decoderWorkersMapRef.current.delete(targetId);
        updateSession(targetId, {
          errorMsg: err instanceof Error ? err.message : String(err),
          phase: "error",
        });
      }
    },
    [catalogManifests, perfEnabled, perfExperiments, stopWorkersForModel, updateSession]
  );

  const handleSendMessage = useCallback(
    (text: string, attachments: ChatAttachment[]) => {
      const infWorker = inferenceWorkerMapRef.current.get(selectedId);
      const sess = sessions[selectedId];
      if (!infWorker || sess.phase !== "ready" || sess.isGenerating) return;

      const userMsg: ChatMessage = {
        role: "user",
        content: text,
        attachments: attachments.length > 0 ? attachments : undefined,
      };
      const nextMsgs: ChatMessage[] = [...sess.messages, userMsg, { role: "assistant", content: "" }];

      updateSession(selectedId, {
        messages: nextMsgs,
        isGenerating: true,
        warningMsg: null,
      });

      infWorker.postMessage({
        type: "generate",
        messages: nextMsgs.slice(0, -1),
        maxNewTokens: 512,
      });
    },
    [selectedId, sessions, updateSession]
  );

  const handleStopGeneration = useCallback(() => {
    const infWorker = inferenceWorkerMapRef.current.get(selectedId);
    infWorker?.postMessage({ type: "interrupt" });
  }, [selectedId]);

  const handleCancelModelRun = useCallback(
    (modelId: ModelId) => {
      stopWorkersForModel(modelId);
      updateSession(modelId, createInitialSession());
    },
    [stopWorkersForModel, updateSession]
  );

  const handleClearCache = async () => {
    stopAllWorkers();
    await clearAllOpfsCache();
    setSessions({
      deepseek: { ...createInitialSession(), statusText: "OPFS browser cache cleared." },
      gemma4: { ...createInitialSession(), statusText: "OPFS browser cache cleared." },
      v2: { ...createInitialSession(), statusText: "OPFS browser cache cleared." },
      prod: { ...createInitialSession(), statusText: "OPFS browser cache cleared." },
    });
  };

  const progressPct = computeProgressPct(currentSession);
  const anyDecoding = Object.values(sessions).some((s) => s.phase === "decoding");
  const disableAnimNow =
    anyDecoding && (!perfEnabled || perfExperiments.uiMode !== "normal");

  return (
    <div
      className="min-h-screen bg-[#FAF8F4] text-[#14171F] flex flex-col"
      data-decoding-noanim={disableAnimNow ? "true" : undefined}
    >
      <SiteHeader activeTab="studio" />

      {/* Compact Top Project Explainer Banner */}
      <div className="border-b border-[#E5E0D5] bg-white/80">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div className="flex flex-col gap-0.5">
            <div className="text-xs sm:text-sm font-bold text-[#14171F]">
              Run real AI models stored entirely inside ordinary X videos — with zero model servers.
            </div>
            <p className="text-xs text-[#4B5563]">
              Every weight byte is encoded into 4K H.264 pixels on X, decoded bit-exact on your browser GPU via WebCodecs + WebGPU QC-LDPC into OPFS, and executed locally.
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-2 text-xs font-semibold">
            <a
              href="/how-it-works"
              className="rounded-lg border border-[#2563EB]/30 bg-[#EFF6FF] px-3 py-1.5 text-[#1D4ED8] hover:bg-[#DBEAFE] transition"
            >
              How It Works →
            </a>
            <a
              href="/gallery"
              className="rounded-lg border border-[#E5E0D5] bg-[#FAF8F4] px-3 py-1.5 text-[#374151] hover:border-[#14171F]/40 transition"
            >
              Static Gallery
            </a>
          </div>
        </div>
      </div>

      {/* Main Studio */}
      <main className="mx-auto grid w-full max-w-7xl flex-1 grid-cols-1 gap-5 p-4 sm:p-6 lg:grid-cols-12">
        {/* LEFT COLUMN: Model Picker + Live X Video Source Proof */}
        <section className="flex flex-col gap-4 lg:col-span-5">
          {/* Model Selector */}
          <div className="rounded-2xl border border-[#E5E0D5] bg-white p-4 shadow-sm">
            <div className="mb-3 flex items-center justify-between">
              <h1 className="text-xs font-bold uppercase tracking-wider text-[#6B7280]">
                1. Choose AI Model Stored on X
              </h1>
              <span className="text-[11px] font-medium text-[#059669]">
                Background-safe switching
              </span>
            </div>

            <div className="grid grid-cols-1 gap-2.5">
              {MODEL_CATALOG.map((item) => {
                const m = catalogManifests[item.id];
                const live = Boolean(m && m.shards?.[0]?.url);
                const active = selectedId === item.id;
                const sess = sessions[item.id];
                const pct = computeProgressPct(sess);

                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelectModel(item.id)}
                    className={`group text-left rounded-xl border p-3.5 transition ${
                      active
                        ? "border-[#2563EB] bg-[#EFF6FF]/65 ring-2 ring-[#2563EB]/20"
                        : "border-[#E5E0D5] bg-[#FAF8F4]/60 hover:border-[#2563EB]/40"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-bold text-[#14171F] text-sm">{item.name}</span>

                      {/* Uniform 2-Category Badge Taxonomy */}
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                            live
                              ? "bg-[#ECFDF5] text-[#059669] border border-[#059669]/25"
                              : "bg-[#FFF7ED] text-[#C2410C] border border-[#FB923C]/30"
                          }`}
                        >
                          <span
                            className={`h-1.5 w-1.5 rounded-full ${
                              live ? "bg-[#059669]" : "bg-[#EA580C]"
                            }`}
                          />
                          {live ? item.formatBadge : "Upload Pending"}
                        </span>
                        <span className="inline-flex items-center rounded-full border border-[#CBD5E1] bg-white px-2 py-0.5 text-[10px] font-semibold text-[#334155]">
                          {item.modalityBadge}
                        </span>
                      </div>
                    </div>

                    <p className="mt-1.5 text-xs text-[#4B5563]">{item.specLine}</p>

                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#6B7280]">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="rounded bg-white border border-[#E5E0D5] px-1.5 py-0.5 font-mono text-[10px]">
                          {item.codecLabel}
                        </span>
                        <span className="font-medium text-[#374151]">{item.vramLabel}</span>
                      </div>

                      {/* Persistent Live Session Pill (visible even when viewing another model!) */}
                      {sess.phase === "decoding" && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-[#2563EB] px-2 py-0.5 text-[10px] font-bold text-white">
                          Decoding {pct}%
                        </span>
                      )}
                      {sess.phase === "loading_model" && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-[#7C3AED] px-2 py-0.5 text-[10px] font-bold text-white">
                          GPU Load {sess.modelLoadPct}%
                        </span>
                      )}
                      {sess.phase === "ready" && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-[#059669] px-2 py-0.5 text-[10px] font-bold text-white">
                          ● Ready · Chat
                        </span>
                      )}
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
                  <div className="text-xs font-bold text-[#14171F]">Live X Video Source</div>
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

            <p className="text-xs leading-relaxed text-[#374151]">{selectedModel.tweetSummary}</p>

            {/* Zero-GPU Lightweight Encoded Frame Preview */}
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
                  <span className="h-2 w-2 rounded-full bg-[#10B981]" />
                  {activeManifest?.v === 2
                    ? "4K PAM-8 SIGNAL · 3840×2160"
                    : `1080P LUMA SHARD #${currentSession.activeShardIdx + 1}/${activeManifest?.shards.length || 28}`}
                </span>
                <span className="rounded bg-white/15 px-1.5 py-0.5 font-mono text-[10px]">
                  Open Live X Video ↗
                </span>
              </div>
            </a>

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

        {/* RIGHT COLUMN: Launch Console -> Animated Signal-to-LLM Decoder -> Upgraded Local WebGPU Chat */}
        <section className="flex flex-col rounded-2xl border border-[#E5E0D5] bg-white shadow-sm overflow-hidden lg:col-span-7 min-h-[600px]">
          {/* Console Header */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E0D5] bg-[#FAF8F4]/70 px-4 py-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-bold text-[#14171F]">
                2. {selectedModel.name} — Browser GPU Runtime
              </span>
              {currentSession.device && (
                <span className="rounded-full bg-[#F5F3FF] border border-[#7C3AED]/25 px-2 py-0.5 text-[11px] font-semibold text-[#7C3AED] max-w-[220px] truncate">
                  {currentSession.device === "webgpu" && currentSession.gpuName
                    ? `WebGPU · ${currentSession.gpuName}`
                    : currentSession.device.toUpperCase()}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              {(currentSession.phase === "decoding" || currentSession.phase === "loading_model") && (
                <button
                  type="button"
                  onClick={() => handleCancelModelRun(selectedId)}
                  className="rounded-lg border border-[#FCA5A5] bg-[#FEF2F2] px-2.5 py-1 text-[11px] font-semibold text-[#B91C1C] hover:bg-[#FEE2E2] transition"
                >
                  Cancel
                </button>
              )}
              {currentSession.phase !== "idle" && (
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
          {currentSession.phase === "idle" && (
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
                onClick={() => launchModel(selectedId)}
                className={`mt-6 inline-flex items-center gap-2 rounded-xl px-6 py-3.5 text-sm font-bold text-white shadow-md transition ${
                  isModelLive
                    ? "bg-[#2563EB] hover:bg-[#1D4ED8] active:scale-[0.99]"
                    : "bg-[#9CA3AF] cursor-not-allowed"
                }`}
              >
                {isModelLive
                  ? `Launch ${selectedModel.name} from X Video`
                  : "X Video Upload Pending"}
              </button>

              {selectedModel.supportsVision && (
                <p className="mt-3 text-xs font-medium text-[#059669]">
                  Supports local text, image (Vision), audio, and code/file prompts on WebGPU.
                </p>
              )}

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

          {/* DECODING / LOADING VIEW WITH SIGNAL -> LLM VISUALIZER */}
          {(currentSession.phase === "decoding" ||
            currentSession.phase === "loading_model" ||
            currentSession.phase === "fetching_manifest") && (
            <div className="flex flex-1 flex-col items-center justify-center p-5 sm:p-6">
              <div className="w-full max-w-xl">
                <DecodeSignalVisualizer
                  phase={currentSession.phase}
                  progressPct={progressPct}
                  modelLoadPct={currentSession.modelLoadPct}
                  framesDecoded={currentSession.framesDecoded}
                  decodeFps={currentSession.decodeFps}
                  isV2={activeManifest?.v === 2}
                  modelName={selectedModel.name}
                />

                <div className="rounded-2xl border border-[#E5E0D5] bg-[#FAF8F4] p-4 sm:p-5">
                  <div className="flex items-center justify-between text-xs font-semibold gap-2">
                    <span className="text-[#2563EB] truncate">{currentSession.statusText}</span>
                    <span className="font-mono text-[#14171F] shrink-0">{progressPct}%</span>
                  </div>
                  <div className="mt-2 h-3 w-full overflow-hidden rounded-full bg-[#E5E0D5]">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-[#2563EB] to-[#059669]"
                      style={{ width: `${Math.max(4, progressPct)}%` }}
                    />
                  </div>

                  {currentSession.phase === "loading_model" && (
                    <div className="mt-3.5 rounded-xl border border-[#7C3AED]/25 bg-white p-3">
                      <div className="flex items-center justify-between text-[11px] font-semibold">
                        <span className="text-[#7C3AED] truncate pr-2">
                          2. {currentSession.modelLoadLabel || "Loading weights from OPFS → WebGPU..."}
                        </span>
                        <span className="font-mono text-[#14171F] shrink-0">
                          {currentSession.modelLoadPct}%
                        </span>
                      </div>
                      <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-[#EDE9FE]">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-[#7C3AED] to-[#2563EB]"
                          style={{ width: `${Math.max(4, currentSession.modelLoadPct)}%` }}
                        />
                      </div>
                    </div>
                  )}

                  <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4 text-xs">
                    <div className="rounded-lg bg-white border border-[#E5E0D5] p-2.5">
                      <div className="text-[10px] text-[#6B7280]">Verified Shards</div>
                      <div className="font-mono font-bold">
                        {currentSession.verifiedShards}/{currentSession.totalShards || 1}
                      </div>
                    </div>
                    <div className="rounded-lg bg-white border border-[#E5E0D5] p-2.5">
                      <div className="text-[10px] text-[#6B7280]">Decode Speed</div>
                      <div className="font-mono font-bold text-[#059669]">
                        {currentSession.decodeFps > 0
                          ? `${currentSession.decodeFps} fps · ${((currentSession.decodeFps * (activeManifest?.v === 2 ? 124.6 : 3.0)) / 1024).toFixed(2)} MB/s`
                          : currentSession.instantBoot
                            ? "OPFS"
                            : "..."}
                      </div>
                    </div>
                    <div className="rounded-lg bg-white border border-[#E5E0D5] p-2.5">
                      <div className="text-[10px] text-[#6B7280]">FEC Repaired</div>
                      <div className="font-mono font-bold">
                        {currentSession.rsRepairedBytes.toLocaleString()} B
                      </div>
                    </div>
                    <div className="rounded-lg bg-white border border-[#E5E0D5] p-2.5">
                      <div className="text-[10px] text-[#6B7280]">Backend</div>
                      <div className="font-mono font-bold uppercase text-[#7C3AED]">
                        {currentSession.decodeBackend === "webgpu" && currentSession.decodeGpuLabel
                          ? `WebGPU · ${currentSession.decodeGpuLabel}`
                          : currentSession.decodeBackend || (activeManifest?.v === 2 ? "QC-LDPC" : "WebGPU")}
                      </div>
                    </div>
                  </div>

                  {currentSession.timingNote && (
                    <div className="mt-2.5 truncate rounded-lg bg-white border border-[#E5E0D5] px-3 py-1.5 font-mono text-[10px] text-[#4B5563]">
                      {currentSession.timingNote}
                    </div>
                  )}

                  {currentSession.lastSha256 && (
                    <div className="mt-2.5 truncate rounded-lg bg-white border border-[#059669]/25 px-3 py-1.5 font-mono text-[11px] text-[#059669]">
                      ✓ SHA-256 verified: {currentSession.lastSha256}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* ERROR VIEW */}
          {currentSession.phase === "error" && (
            <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
              <div className="max-w-md rounded-2xl border border-[#FCA5A5] bg-[#FEF2F2] p-5">
                <div className="text-sm font-bold text-[#B91C1C]">Runtime Error</div>
                <p className="mt-1.5 text-xs text-[#7F1D1D] break-words">
                  {currentSession.errorMsg}
                </p>
                <div className="mt-4 flex justify-center gap-2">
                  <button
                    type="button"
                    onClick={() => launchModel(selectedId)}
                    className="rounded-lg bg-[#2563EB] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1D4ED8]"
                  >
                    Retry Launch
                  </button>
                  <button
                    type="button"
                    onClick={() => updateSession(selectedId, createInitialSession())}
                    className="rounded-lg bg-[#14171F] px-4 py-2 text-xs font-semibold text-white hover:bg-[#374151]"
                  >
                    Back
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* READY CHAT VIEW */}
          {currentSession.phase === "ready" && (
            <ChatWorkspace
              modelName={selectedModel.name}
              supportsVision={selectedModel.supportsVision}
              supportsAudio={selectedModel.supportsAudio}
              device={currentSession.device}
              gpuName={currentSession.gpuName}
              isIntegratedGpu={currentSession.isIntegratedGpu}
              opfsFilesServed={currentSession.opfsFilesServed}
              warningMsg={currentSession.warningMsg}
              messages={currentSession.messages}
              isGenerating={currentSession.isGenerating}
              tokensPerSec={currentSession.tokensPerSec}
              starterPrompts={selectedModel.starterPrompts}
              onSend={handleSendMessage}
              onStop={handleStopGeneration}
              onClearChat={() => updateSession(selectedId, { messages: [], tokensPerSec: 0 })}
            />
          )}
        </section>
      </main>
    </div>
  );
}
