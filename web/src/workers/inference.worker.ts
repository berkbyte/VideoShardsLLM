/// <reference lib="webworker" />

import {
  AutoModelForCausalLM,
  AutoTokenizer,
  Gemma4ForConditionalGeneration,
  Gemma4Processor,
  InterruptableStoppingCriteria,
  RawImage,
  TextStreamer,
  env,
} from "@huggingface/transformers";
import { readModelFileFromOpfs } from "../lib/opfs";
import type { ChatMessage, XManifest } from "../lib/types";

declare const self: DedicatedWorkerGlobalScope;

// Preserve original fetch only for non-HF local assets (e.g. ORT wasm binaries if loaded locally)
const originalFetch = self.fetch.bind(self);

let activeManifest: XManifest | null = null;
let activeManifestKey: string | null = null;
let isGemma4Model = false;
/* eslint-disable @typescript-eslint/no-explicit-any */
let tokenizer: any = null;
let processor: any = null;
let model: any = null;
/* eslint-enable @typescript-eslint/no-explicit-any */
let activeDevice: "webgpu" | "wasm" = "webgpu";
let opfsFilesServed = 0;
let activeStoppingCriteria: InterruptableStoppingCriteria | null = null;

/**
 * Intercept all fetch calls inside the inference worker.
 * Any Hugging Face model file request is served 100% from OPFS — zero network
 * requests ever reach huggingface.co at runtime.
 */
self.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
  const urlStr =
    typeof input === "string"
      ? input
      : input instanceof URL
      ? input.href
      : input.url;

  if (activeManifest && activeManifestKey) {
    const modelId = activeManifest.model_id;
    // Match https://huggingface.co/<model_id>/resolve/main/<relPath> or /models/<model_id>/<relPath>
    const hfPrefix = `/${modelId}/resolve/main/`;
    const idx = urlStr.indexOf(hfPrefix);
    if (idx !== -1) {
      const relPath = decodeURIComponent(
        urlStr.slice(idx + hfPrefix.length).split("?")[0]
      );
      const blob = await readModelFileFromOpfs(
        activeManifestKey,
        activeManifest,
        relPath
      );
      if (!blob) {
        return new Response(`File not found in OPFS: ${relPath}`, {
          status: 404,
          statusText: "Not Found",
        });
      }
      opfsFilesServed++;
      const contentType = relPath.endsWith(".json")
        ? "application/json"
        : "application/octet-stream";

      const method = (init?.method || "GET").toUpperCase();
      if (method === "HEAD") {
        return new Response(null, {
          status: 200,
          headers: {
            "Content-Type": contentType,
            "Content-Length": String(blob.size),
            "Accept-Ranges": "bytes",
            "X-Served-From": "OPFS",
          },
        });
      }

      const rangeHeader =
        init?.headers instanceof Headers
          ? init.headers.get("range")
          : Array.isArray(init?.headers)
          ? init.headers.find(([k]) => k.toLowerCase() === "range")?.[1]
          : init?.headers && typeof init.headers === "object"
          ? (init.headers as Record<string, string>).range ||
            (init.headers as Record<string, string>).Range
          : null;

      if (rangeHeader && rangeHeader.startsWith("bytes=")) {
        const [startStr, endStr] = rangeHeader.slice(6).split("-");
        const start = startStr ? parseInt(startStr, 10) : 0;
        const end = endStr ? Math.min(blob.size - 1, parseInt(endStr, 10)) : blob.size - 1;
        const sliced = blob.slice(start, end + 1);
        return new Response(sliced, {
          status: 206,
          headers: {
            "Content-Type": contentType,
            "Content-Length": String(sliced.size),
            "Content-Range": `bytes ${start}-${end}/${blob.size}`,
            "Accept-Ranges": "bytes",
            "X-Served-From": "OPFS",
          },
        });
      }

      return new Response(blob, {
        status: 200,
        headers: {
          "Content-Type": contentType,
          "Content-Length": String(blob.size),
          "Accept-Ranges": "bytes",
          "X-Served-From": "OPFS",
        },
      });
    }

    // Hard block any other huggingface.co requests to guarantee offline OPFS-only execution
    if (urlStr.includes("huggingface.co")) {
      return new Response("Blocked remote Hugging Face request (OPFS-only mode)", {
        status: 404,
      });
    }
  }

  return originalFetch(input, init);
};

async function detectWebGpu(): Promise<{
  supported: boolean;
  hasF16?: boolean;
  gpuName?: string;
  isIntegrated?: boolean;
  reason?: string;
}> {
  const nav = self.navigator as Navigator & {
    gpu?: {
      requestAdapter: (opts?: { powerPreference?: string }) => Promise<{
        features?: Set<string>;
        info?: { vendor?: string; architecture?: string; description?: string; device?: string };
        requestAdapterInfo?: () => Promise<{ vendor?: string; architecture?: string; description?: string; device?: string }>;
      } | null>;
    };
  };
  if (!nav.gpu) {
    return {
      supported: false,
      reason: "WebGPU (navigator.gpu) is not supported in this browser.",
    };
  }
  try {
    // Prefer discrete GPU on dual-GPU laptops (e.g. Intel iGPU + NVIDIA/AMD dGPU)
    const adapter =
      (await nav.gpu.requestAdapter({ powerPreference: "high-performance" })) ??
      (await nav.gpu.requestAdapter());
    if (!adapter) {
      return {
        supported: false,
        reason: "No compatible WebGPU adapter was found.",
      };
    }
    const hasF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
    let info = adapter.info;
    if (!info && typeof adapter.requestAdapterInfo === "function") {
      try {
        info = await adapter.requestAdapterInfo();
      } catch {
        // ignore
      }
    }
    const rawName = [info?.description, info?.vendor, info?.architecture]
      .filter(Boolean)
      .join(" ")
      .trim();
    const gpuName = info?.description || rawName || "WebGPU Adapter";
    const lower = rawName.toLowerCase();
    const isIntegrated =
      lower.includes("intel") ||
      lower.includes("uhd") ||
      lower.includes("iris") ||
      lower.includes("swiftshader") ||
      lower.includes("microsoft basic") ||
      (lower.includes("amd") && lower.includes("radeon(tm) graphics"));
    return { supported: true, hasF16, gpuName, isIntegrated };
  } catch (err) {
    return {
      supported: false,
      reason: `Failed to initialize WebGPU: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

async function loadModelFromOpfs(manifest: XManifest, manifestKey: string) {
  activeManifest = manifest;
  activeManifestKey = manifestKey;
  isGemma4Model = manifest.model_id.toLowerCase().includes("gemma-4");
  tokenizer = null;
  processor = null;
  model = null;
  opfsFilesServed = 0;

  env.allowLocalModels = false;
  env.allowRemoteModels = true;
  env.useBrowserCache = false;
  // Reduce WASM linear-memory pressure, load >25MiB ORT WASM engine from jsDelivr (Cloudflare Pages 25MiB limit),
  // & force discrete GPU preference in ONNX Runtime WebGPU!
  if (env.backends?.onnx?.wasm) {
    env.backends.onnx.wasm.numThreads = 1;
    env.backends.onnx.wasm.wasmPaths =
      "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/";
  }
  const onnxBackend = env.backends?.onnx as Record<string, unknown> | undefined;
  if (onnxBackend) {
    const webgpuCfg = (onnxBackend.webgpu as Record<string, unknown> | undefined) ?? {};
    webgpuCfg.powerPreference = "high-performance";
    onnxBackend.webgpu = webgpuCfg;
  }

  self.postMessage({
    type: "status",
    stage: "loading",
    message: isGemma4Model
      ? "Loading Gemma 4 processor & tokenizer from OPFS..."
      : "Loading tokenizer from OPFS...",
  });

  if (isGemma4Model) {
    processor = await Gemma4Processor.from_pretrained(manifest.model_id);
    tokenizer = processor.tokenizer ?? (await AutoTokenizer.from_pretrained(manifest.model_id));
  } else {
    tokenizer = await AutoTokenizer.from_pretrained(manifest.model_id);
  }

  const gpuCheck = await detectWebGpu();
  let warning: string | undefined;

  const lowMemSessionOptions = {
    enableCpuMemArena: false,
    enableMemPattern: false,
    graphOptimizationLevel: "disabled" as const,
  };

  const fileLoadedMap = new Map<string, { loaded: number; total: number }>();
  let lastLoadProgMs = 0;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const progressCallback = (info: any) => {
    if (!info) return;
    const file = String(info.file || "");
    if (typeof info.loaded === "number" && typeof info.total === "number" && info.total > 0) {
      fileLoadedMap.set(file || "weights", { loaded: info.loaded, total: info.total });
    } else if (info.status === "done" && file) {
      const prev = fileLoadedMap.get(file);
      if (prev) fileLoadedMap.set(file, { loaded: prev.total, total: prev.total });
    }
    const now = performance.now();
    if (now - lastLoadProgMs < 150 && info.status !== "done" && info.status !== "ready") {
      return;
    }
    lastLoadProgMs = now;
    let sumLoaded = 0;
    let sumTotal = 0;
    for (const v of fileLoadedMap.values()) {
      sumLoaded += v.loaded;
      sumTotal += v.total;
    }
    const denom = Math.max(sumTotal, manifest.total_bytes || 1);
    const pct = Math.min(99, Math.round((sumLoaded / denom) * 100));
    self.postMessage({
      type: "load_progress",
      file: file.split("/").pop() || file,
      status: String(info.status || "progress"),
      loadedBytes: sumLoaded,
      totalBytes: denom,
      pct,
    });
  };

  const loadForDevice = async (dev: "webgpu" | "wasm") => {
    if (isGemma4Model) {
      const isQatMobile =
        manifest.model_id.toLowerCase().includes("qat-mobile") || manifest.dtype === "q2f16";
      const gemmaDtype = isQatMobile
        ? {
            embed_tokens: "q2f16",
            audio_encoder: "q2f16",
            vision_encoder: "fp16",
            decoder_model_merged: "q2f16",
          }
        : manifest.dtype;
      return Gemma4ForConditionalGeneration.from_pretrained(manifest.model_id, {
        device: dev,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        dtype: gemmaDtype as any,
        session_options: lowMemSessionOptions,
        progress_callback: progressCallback,
      });
    }
    return AutoModelForCausalLM.from_pretrained(manifest.model_id, {
      device: dev,
      dtype: manifest.dtype as "q4f16" | "q4",
      session_options: lowMemSessionOptions,
      progress_callback: progressCallback,
    });
  };

  if (gpuCheck.supported) {
    activeDevice = "webgpu";
    try {
      self.postMessage({
        type: "status",
        stage: "loading",
        message: `Loading ${manifest.model_id} (${manifest.dtype}) onto WebGPU from OPFS...`,
      });
      model = await loadForDevice("webgpu");
    } catch (err) {
      warning = `WebGPU initialization failed (${
        err instanceof Error ? err.message : String(err)
      }). Falling back to WASM...`;
      activeDevice = "wasm";
    }
  } else {
    warning = `${gpuCheck.reason} Falling back to WASM (CPU) runtime.`;
    activeDevice = "wasm";
  }

  if (!model && activeDevice === "wasm") {
    self.postMessage({
      type: "warning",
      message: warning || "Falling back to WASM runtime...",
    });
    model = await loadForDevice("wasm");
  }

  self.postMessage({
    type: "ready",
    device: activeDevice,
    gpuName: gpuCheck.gpuName,
    isIntegrated: gpuCheck.isIntegrated,
    warning,
    opfsFilesServed,
    modelId: manifest.model_id,
    dtype: manifest.dtype,
  });
}

async function generateReply(messages: ChatMessage[], maxNewTokens = 256) {
  if (!tokenizer || !model) {
    throw new Error("Model is not loaded yet.");
  }

  // Bound conversation window for weak/integrated GPUs (~2048-token KV-cache ceiling)
  const MAX_HISTORY_CHARS = 6000;
  const trimmedHistory: ChatMessage[] = [];
  let charBudget = MAX_HISTORY_CHARS;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (trimmedHistory.length > 0 && charBudget - m.content.length < 0) break;
    trimmedHistory.unshift(m);
    charBudget -= m.content.length;
  }

  const promptMessages: ChatMessage[] = [
    {
      role: "system",
      content:
        "You are VideoShardsLLM, a helpful local AI assistant running directly in the user's browser from weights streamed out of X videos. Keep answers clear, friendly, and concise.",
    },
    ...trimmedHistory,
  ];

  // Apply chat template (Gemma 4 uses Gemma4Processor with multimodal image/audio; Qwen3 uses AutoTokenizer)
  let inputs: Record<string, unknown>;
  if (isGemma4Model && processor) {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const rawImages: any[] = [];
    const audioArrays: Float32Array[] = [];
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const multimodalMessages: any[] = [];

    for (const msg of promptMessages) {
      const atts = msg.attachments ?? [];
      const textParts: string[] = [];
      for (const a of atts) {
        if (a.kind === "text" && a.textContent) {
          textParts.push(`[File: ${a.name}]\n${a.textContent}`);
        }
      }
      if (msg.content) textParts.push(msg.content);
      const combinedText = textParts.join("\n\n");

      const mediaAtts = atts.filter((a) => a.kind === "image" || a.kind === "audio");
      if (msg.role === "user" && mediaAtts.length > 0) {
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const contentItems: any[] = [];
        for (const a of mediaAtts) {
          if (a.kind === "image" && a.dataUrl) {
            const img = await RawImage.read(a.dataUrl);
            rawImages.push(img);
            contentItems.push({ type: "image" });
          } else if (a.kind === "audio" && a.audioPcm && a.audioPcm.length > 0) {
            audioArrays.push(a.audioPcm);
            contentItems.push({ type: "audio" });
          }
        }
        if (combinedText) {
          contentItems.push({ type: "text", text: combinedText });
        }
        multimodalMessages.push({ role: msg.role, content: contentItems });
      } else {
        multimodalMessages.push({ role: msg.role, content: combinedText });
      }
    }

    const prompt = processor.apply_chat_template(multimodalMessages, {
      enable_thinking: false,
      add_generation_prompt: true,
    });
    inputs = (await processor(
      prompt,
      rawImages.length > 0 ? rawImages : null,
      audioArrays.length > 0 ? audioArrays : null,
      { add_special_tokens: false }
    )) as Record<string, unknown>;
  } else {
    const textMessages = promptMessages.map((msg) => {
      const textAtts = (msg.attachments ?? [])
        .filter((a) => a.kind === "text" && a.textContent)
        .map((a) => `[File: ${a.name}]\n${a.textContent}`);
      const content = textAtts.length > 0 ? `${textAtts.join("\n\n")}\n\n${msg.content}` : msg.content;
      return { role: msg.role, content };
    });
    inputs = tokenizer.apply_chat_template(textMessages, {
      add_generation_prompt: true,
      return_dict: true,
      enable_thinking: false,
    } as Record<string, unknown>) as Record<string, unknown>;
  }

  let tokenCount = 0;
  let firstTokenTime = 0;
  const genStart = performance.now();

  const streamer = new TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk: string) => {
      const now = performance.now();
      if (tokenCount === 0) {
        firstTokenTime = now;
      }
      tokenCount++;
      const elapsedSec = Math.max(0.001, (now - (firstTokenTime || genStart)) / 1000);
      const tps = tokenCount > 1 ? Math.round((tokenCount / elapsedSec) * 10) / 10 : 0;
      self.postMessage({
        type: "token",
        chunk,
        tokensPerSec: tps,
        tokenCount,
      });
    },
  });

  activeStoppingCriteria = new InterruptableStoppingCriteria();

  try {
    await model.generate({
      ...(inputs as Record<string, unknown>),
      max_new_tokens: maxNewTokens,
      do_sample: true,
      temperature: 0.6,
      top_p: 0.9,
      streamer,
      stopping_criteria: activeStoppingCriteria,
    } as Parameters<typeof model.generate>[0]);
  } finally {
    activeStoppingCriteria = null;
  }

  const totalSec = Math.max(0.001, (performance.now() - (firstTokenTime || genStart)) / 1000);
  const finalTps = Math.round((tokenCount / totalSec) * 10) / 10;

  self.postMessage({
    type: "done",
    tokensPerSec: finalTps,
    tokenCount,
  });
}

self.onmessage = async (event: MessageEvent) => {
  const data = event.data;
  try {
    if (data.type === "load") {
      await loadModelFromOpfs(data.manifest, data.manifestKey);
    } else if (data.type === "generate") {
      await generateReply(data.messages, data.maxNewTokens ?? 256);
    } else if (data.type === "interrupt") {
      activeStoppingCriteria?.interrupt();
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
