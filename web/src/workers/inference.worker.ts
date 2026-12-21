/// <reference lib="webworker" />

import {
  AutoModelForCausalLM,
  AutoTokenizer,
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
let tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>> | null = null;
let model: Awaited<ReturnType<typeof AutoModelForCausalLM.from_pretrained>> | null = null;
let activeDevice: "webgpu" | "wasm" = "webgpu";
let opfsFilesServed = 0;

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
      return new Response(blob, {
        status: 200,
        headers: {
          "Content-Type": contentType,
          "Content-Length": String(blob.size),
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
  opfsFilesServed = 0;

  env.allowLocalModels = false;
  env.allowRemoteModels = true;
  env.useBrowserCache = false;
  // Reduce WASM linear-memory pressure & force discrete GPU preference in ONNX Runtime WebGPU!
  if (env.backends?.onnx?.wasm) {
    env.backends.onnx.wasm.numThreads = 1;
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
    message: "Loading tokenizer from OPFS...",
  });

  tokenizer = await AutoTokenizer.from_pretrained(manifest.model_id);

  const gpuCheck = await detectWebGpu();
  let warning: string | undefined;

  const lowMemSessionOptions = {
    enableCpuMemArena: false,
    enableMemPattern: false,
    graphOptimizationLevel: "disabled" as const,
  };

  if (gpuCheck.supported) {
    activeDevice = "webgpu";
    try {
      self.postMessage({
        type: "status",
        stage: "loading",
        message: `Loading ${manifest.model_id} (${manifest.dtype}) onto WebGPU from OPFS...`,
      });
      model = await AutoModelForCausalLM.from_pretrained(manifest.model_id, {
        device: "webgpu",
        dtype: manifest.dtype as "q4f16" | "q4",
        session_options: lowMemSessionOptions,
      });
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
    model = await AutoModelForCausalLM.from_pretrained(manifest.model_id, {
      device: "wasm",
      dtype: manifest.dtype as "q4f16" | "q4",
      session_options: lowMemSessionOptions,
    });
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

  // Apply chat template (disable Qwen3 verbose thinking if supported, or handle gracefully)
  const inputs = tokenizer.apply_chat_template(promptMessages, {
    add_generation_prompt: true,
    return_dict: true,
    enable_thinking: false,
  } as Record<string, unknown>);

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

  await model.generate({
    ...(inputs as Record<string, unknown>),
    max_new_tokens: maxNewTokens,
    do_sample: true,
    temperature: 0.6,
    top_p: 0.9,
    streamer,
  } as Parameters<typeof model.generate>[0]);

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
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
