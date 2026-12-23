"use client";

import React, { useEffect, useRef, useState } from "react";
import { XMarkIcon } from "@/components/ArtVectors";
import type { XManifest } from "@/lib/types";

interface ExhibitItem {
  id: "v2" | "gemma4" | "prod";
  exhibitNo: string;
  title: string;
  subtitle: string;
  tweetUrl: string;
  handle: string;
  manifestUrl: string;
  previewGif: string;
  specs: { label: string; value: string }[];
  notes: string;
}

const EXHIBITS: ExhibitItem[] = [
  {
    id: "v2",
    exhibitNo: "EXHIBIT 01 · v2-4K",
    title: "Qwen3-4B-Instruct (Single 4K X Video)",
    subtitle: "4-Billion-Parameter LLM Encoded Inside One 52-Minute 4K H.264 Stream",
    tweetUrl: "https://x.com/besiktaspokemon/status/2135162400349262301",
    handle: "@besiktaspokemon",
    manifestUrl: "/v2/manifest.json",
    previewGif: "/previews/v2-4k.jpg",
    specs: [
      { label: "Resolution", value: "3840×2160 @ 6 fps" },
      { label: "Modulation", value: "4×4 Gray PAM-8" },
      { label: "FEC", value: "Z=64 QC-IRA-LDPC + RS(255,245)" },
      { label: "Video Count", value: "1 Single Video (52m 48s)" },
      { label: "Model Size", value: "2.70 GiB → 2.25 GiB (VS2Z)" },
      { label: "Live Bitrate", value: "19.84 Mbps HLS fMP4" },
    ],
    notes:
      "Every 3-second HLS fMP4 segment (.m4s) carries 18 frames = 1 independent 2.30 MB Super-Block verified bit-exact against SHA-256.",
  },
  {
    id: "gemma4",
    exhibitNo: "EXHIBIT 02 · v2-4K · Google",
    title: "Gemma 4 E2B Instruct (Single 4K X Video)",
    subtitle: "Google's Latest Multimodal Gemma 4 E2B (QAT) Encoded Inside One 47-Minute 4K H.264 Stream",
    tweetUrl: "https://x.com/besiktaspokemon/status/2135858378761273791",
    handle: "@besiktaspokemon",
    manifestUrl: "/gemma4/manifest.json",
    previewGif: "/previews/gemma4-4k.jpg",
    specs: [
      { label: "Resolution", value: "3840×2160 @ 6 fps" },
      { label: "Modulation", value: "4×4 Gray PAM-8" },
      { label: "FEC", value: "Z=64 QC-IRA-LDPC + RS(255,245)" },
      { label: "Video Count", value: "1 Single Video (47m 24s)" },
      { label: "Model Size", value: "2.42 GiB → 2.02 GiB (VS2Z)" },
      { label: "Runtime", value: "Transformers.js v4 · WebGPU" },
    ],
    notes:
      "Full Google DeepMind Gemma 4 E2B Instruct QAT ONNX weights (decoder + embeddings + vision + audio encoders) recovered bit-exact into OPFS.",
  },
  {
    id: "prod",
    exhibitNo: "EXHIBIT 03 · v1-1080p",
    title: "Qwen3-1.7B (28 × 1080p X Video Replies)",
    subtitle: "The First LLM Hosted Entirely Across an X Video Thread",
    tweetUrl: "https://x.com/besiktaspokemon/status/2134327925553971459",
    handle: "@besiktaspokemon",
    manifestUrl: "/prod/manifest.json",
    previewGif: "/previews/v1-1080p.jpg",
    specs: [
      { label: "Resolution", value: "1920×1080 @ 30 fps" },
      { label: "Modulation", value: "8×8 Binary Luma" },
      { label: "FEC", value: "RS(255, 204) + CRC-32" },
      { label: "Video Count", value: "28 X Video Replies" },
      { label: "Model Size", value: "1.34 GiB (q4f16)" },
      { label: "Total Frames", value: "470,486 frames" },
    ],
    notes:
      "Original v1 proof-of-concept thread where each 50 MB model shard is encoded into a 9.5-minute 1080p H.264 reply video on X.",
  },
];

function unwrapDirectVideoUrl(rawUrl: string): string {
  try {
    if (rawUrl.startsWith("/proxy?")) {
      const params = new URLSearchParams(rawUrl.slice("/proxy?".length));
      const inner = params.get("url");
      if (inner) return inner;
    }
  } catch {
    // ignore malformed URL
  }
  return rawUrl;
}

export function StaticGallery() {
  const [manifests, setManifests] = useState<Record<string, XManifest | null>>({});
  const [activeVideoKey, setActiveVideoKey] = useState<string | null>(null);
  const [tabPausedNotice, setTabPausedNotice] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const out: Record<string, XManifest | null> = {};
      for (const ex of EXHIBITS) {
        try {
          const r = await fetch(ex.manifestUrl);
          out[ex.id] = r.ok ? ((await r.json()) as XManifest) : null;
        } catch {
          out[ex.id] = null;
        }
      }
      if (!cancelled) setManifests(out);
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Automatically pause ALL playing videos whenever this tab loses visibility or focus -> 0% background GPU!
  useEffect(() => {
    const pauseAllVideos = () => {
      const root = containerRef.current;
      if (!root) return;
      const vids = root.querySelectorAll("video");
      let pausedAny = false;
      vids.forEach((v) => {
        if (!v.paused) {
          v.pause();
          pausedAny = true;
        }
      });
      if (pausedAny) setTabPausedNotice(true);
    };

    const onVisibility = () => {
      if (document.hidden) pauseAllVideos();
    };
    const onBlur = () => {
      pauseAllVideos();
    };

    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("blur", onBlur);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  return (
    <div ref={containerRef} className="min-h-screen bg-[#FAF8F4] text-[#14171F] flex flex-col">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-[#E5E0D5] bg-[#FAF8F4]/90 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <a
              href="/"
              className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#14171F] text-white hover:bg-[#2563EB] transition"
            >
              <XMarkIcon className="h-4 w-4" />
            </a>
            <div className="flex items-baseline gap-2">
              <span className="font-bold tracking-tight text-base">Static Gallery</span>
              <span className="hidden sm:inline-block rounded-full bg-[#F5F3FF] border border-[#7C3AED]/25 px-2 py-0.5 text-[11px] font-medium text-[#7C3AED]">
                Museum of Video-Hosted AI Weights
              </span>
            </div>
          </div>

          <nav className="flex items-center gap-2 text-xs font-medium">
            <a
              href="/"
              className="rounded-lg border border-[#2563EB]/30 bg-[#EFF6FF] px-3 py-1.5 font-semibold text-[#2563EB] hover:bg-[#DBEAFE] transition"
            >
              ← Back to Studio
            </a>
            <a
              href="https://www.alphaxiv.org/abs/2612.videoshardsllm"
              target="_blank"
              rel="noreferrer"
              className="hidden sm:inline-block rounded-lg border border-[#E5E0D5] bg-white px-2.5 py-1.5 text-[#374151] hover:border-[#2563EB]/50 transition"
            >
              Paper
            </a>
            <a
              href="https://github.com/berkbyte/VideoShardsLLM"
              target="_blank"
              rel="noreferrer"
              className="hidden sm:inline-block rounded-lg border border-[#E5E0D5] bg-white px-2.5 py-1.5 text-[#374151] hover:border-[#14171F]/50 transition"
            >
              GitHub
            </a>
          </nav>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6 space-y-8">
        {/* Museum Intro Banner */}
        <section className="rounded-2xl border border-[#E5E0D5] bg-white p-6 shadow-sm flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-[#14171F]">
              VideoShardsLLM — Static Video Archive
            </h1>
            <p className="mt-1 text-sm text-[#4B5563] max-w-2xl">
              Browse the original H.264 video weights hosted on X (<span className="font-mono">video.twimg.com</span>). Videos load strictly on click and automatically pause whenever this tab is inactive so zero GPU or bandwidth is used in the background.
            </p>
          </div>
          <div className="shrink-0 rounded-xl border border-[#059669]/25 bg-[#ECFDF5] px-3.5 py-2 text-xs text-[#065F46]">
            <div className="font-bold">Zero Background GPU</div>
            <div className="text-[11px] opacity-85">
              {tabPausedNotice
                ? "Auto-paused while you were away"
                : "Auto-pauses on tab switch / blur"}
            </div>
          </div>
        </section>

        {/* Exhibits */}
        {EXHIBITS.map((ex) => {
          const manifest = manifests[ex.id];
          const shards = manifest?.shards || [];
          return (
            <section
              key={ex.id}
              className="rounded-2xl border border-[#E5E0D5] bg-white p-6 shadow-sm space-y-5"
            >
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E5E0D5] pb-4">
                <div>
                  <div className="text-[11px] font-mono font-bold uppercase tracking-wider text-[#2563EB]">
                    {ex.exhibitNo}
                  </div>
                  <h2 className="mt-0.5 text-xl font-bold text-[#14171F]">{ex.title}</h2>
                  <p className="mt-1 text-xs text-[#4B5563]">{ex.subtitle}</p>
                </div>
                <div className="flex items-center gap-2">
                  <a
                    href={ex.tweetUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[#14171F] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#2563EB] transition"
                  >
                    <XMarkIcon className="h-3.5 w-3.5" />
                    View Post on X ↗
                  </a>
                  <a
                    href="/"
                    className="rounded-xl border border-[#E5E0D5] bg-[#FAF8F4] px-3.5 py-2 text-xs font-semibold text-[#14171F] hover:border-[#2563EB] hover:text-[#2563EB] transition"
                  >
                    Run in Studio
                  </a>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
                {ex.specs.map((sp) => (
                  <div
                    key={sp.label}
                    className="rounded-xl border border-[#E5E0D5] bg-[#FAF8F4] p-2.5"
                  >
                    <div className="text-[10px] uppercase tracking-wide text-[#6B7280]">
                      {sp.label}
                    </div>
                    <div className="mt-0.5 text-xs font-bold text-[#14171F]">{sp.value}</div>
                  </div>
                ))}
              </div>

              <p className="text-xs text-[#4B5563] leading-relaxed">{ex.notes}</p>

              {/* Click-to-Play Live Video Shards (Never Autoplays!) */}
              <div
                className={
                  shards.length <= 1
                    ? "grid grid-cols-1 max-w-2xl"
                    : "grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4"
                }
              >
                {shards.map((shard, idx) => {
                  const vKey = `${ex.id}-${shard.id}`;
                  const isPlaying = activeVideoKey === vKey;
                  const playableUrl = unwrapDirectVideoUrl(shard.preview_url || shard.url);
                  return (
                    <div
                      key={vKey}
                      className="overflow-hidden rounded-xl border border-[#E5E0D5] bg-[#0F1117] flex flex-col"
                    >
                      <div className="relative aspect-video bg-black">
                        {isPlaying ? (
                          <video
                            src={playableUrl}
                            controls
                            autoPlay
                            muted
                            playsInline
                            className="h-full w-full object-cover"
                            onPlay={() => setTabPausedNotice(false)}
                          />
                        ) : (
                          <button
                            type="button"
                            onClick={() => {
                              setTabPausedNotice(false);
                              setActiveVideoKey(vKey);
                            }}
                            className="group relative h-full w-full text-left"
                          >
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img
                              src={ex.previewGif}
                              alt={`Shard ${idx + 1} static preview`}
                              style={{ imageRendering: "pixelated" }}
                              className="h-full w-full object-cover opacity-75 group-hover:opacity-95 transition"
                            />
                            <div className="absolute inset-0 flex items-center justify-center">
                              <span className="rounded-full bg-black/75 border border-white/25 px-3.5 py-1.5 text-xs font-semibold text-white backdrop-blur-sm group-hover:bg-[#2563EB] transition">
                                ▶ Play Live X Video
                              </span>
                            </div>
                          </button>
                        )}
                      </div>
                      <div className="flex items-center justify-between bg-[#14171F] px-3 py-2 text-[11px] text-[#D1D5DB] font-mono">
                        <span>
                          {shards.length === 1
                            ? "4K Master Stream"
                            : `Shard #${idx + 1}/${shards.length}`}
                        </span>
                        <span className="text-[#9CA3AF]">
                          {shard.frames.toLocaleString()}f · {shard.sha256.slice(0, 8)}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>
          );
        })}
      </main>
    </div>
  );
}
