import type { Metadata } from "next";
import Link from "next/link";
import {
  LumaFilmStrip,
  VectorStageLuma,
  VectorStageOpfs,
  VectorStageWebCodecs,
  VectorStageWebGpu,
  XMarkIcon,
} from "@/components/ArtVectors";

const SITE_URL = (
  process.env.NEXT_PUBLIC_SITE_URL ||
  (process.env.VERCEL_PROJECT_PRODUCTION_URL
    ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}`
    : process.env.VERCEL_URL
    ? `https://${process.env.VERCEL_URL}`
    : "https://videoshardsllm.pages.dev")
).replace(/\/+$/, "");

export const metadata: Metadata = {
  title: "VideoShardsLLM — AI Stored Inside X Videos",
  description:
    "Zero installs, no downloads, no external AI server. Qwen3-1.7B streams directly from X videos via WebCodecs and runs in your browser on desktop & mobile.",
  openGraph: {
    type: "website",
    url: SITE_URL,
    siteName: "VideoShardsLLM",
    title: "VideoShardsLLM — AI Stored Inside X Videos",
    description:
      "Zero installs. Streams Qwen3-1.7B directly from X videos via WebCodecs and runs in your browser on desktop & mobile.",
    images: [
      {
        url: `${SITE_URL}/card-preview.png`,
        width: 1200,
        height: 675,
        alt: "VideoShardsLLM — Qwen3-1.7B Stored Inside X Videos",
      },
    ],
  },
  other: {
    "twitter:card": "player",
    "twitter:site": "@besiktaspokemon",
    "twitter:creator": "@besiktaspokemon",
    "twitter:title": "VideoShardsLLM — AI Stored Inside X Videos",
    "twitter:description":
      "Zero installs. Streams Qwen3-1.7B directly from X videos via WebCodecs and runs in your browser on desktop & mobile.",
    "twitter:image": `${SITE_URL}/card-preview.png`,
    "twitter:image:alt": "VideoShardsLLM — Qwen3-1.7B Stored Inside X Videos",
    "twitter:player": `${SITE_URL}/embed?manifest=prod`,
    "twitter:player:width": "640",
    "twitter:player:height": "480",
  },
};

const PIPELINE_STAGES = [
  {
    num: "01",
    tag: "HOSTED ON X · H.264 LUMA",
    badgeClass: "bg-[#FFF1ED] text-[#FF5A36] border-[#FF5A36]/25",
    cardBorder: "hover:border-[#FF5A36]/45",
    title: "Model Weights Live Inside X Videos",
    summary:
      "Qwen3-1.7B (4-bit ONNX) is split into 50 MB shards and encoded into 1920×1080 monochrome Luma (Y = 16 / 235) 8×8 blocks with checkerboard calibration borders and 25% Reed-Solomon FEC — surviving X's video compression with 100% bit-exact accuracy.",
    Illustration: VectorStageLuma,
  },
  {
    num: "02",
    tag: "STREAMING · WEBCODECS",
    badgeClass: "bg-[#EFF6FF] text-[#2563EB] border-[#2563EB]/25",
    cardBorder: "hover:border-[#2563EB]/45",
    title: "Decoded Live in Your Browser",
    summary:
      "When you open the X Player Card, mp4box.js streams the MP4 directly from X and feeds H.264 packets into your device's hardware VideoDecoder. Parallel workers extract the Y-plane Luma blocks on the fly — nothing is downloaded to your device's Downloads folder.",
    Illustration: VectorStageWebCodecs,
  },
  {
    num: "03",
    tag: "VERIFIED · SHA-256 SANDBOX",
    badgeClass: "bg-[#ECFDF5] text-[#059669] border-[#059669]/25",
    cardBorder: "hover:border-[#059669]/45",
    title: "Bit-Exact Check & Instant Re-Open",
    summary:
      "Every frame passes CRC-32 or GF(256) Reed-Solomon repair, then each shard is verified via crypto.subtle SHA-256 and kept inside the browser's private sandbox (OPFS) so revisiting boots instantaneously — with one-click Clear anytime.",
    Illustration: VectorStageOpfs,
  },
  {
    num: "04",
    tag: "ALL OS & MOBILE · WEBGPU + WASM",
    badgeClass: "bg-[#F5F3FF] text-[#7C3AED] border-[#7C3AED]/25",
    cardBorder: "hover:border-[#7C3AED]/45",
    title: "Runs Directly on Your GPU or CPU",
    summary:
      "@huggingface/transformers runs Qwen3-1.7B right inside your browser on WebGPU (with automatic WASM fallback for mobile & older devices). Zero installs, zero API keys, and zero runtime requests to Hugging Face.",
    Illustration: VectorStageWebGpu,
  },
];

const HIGHLIGHTS = [
  {
    label: "Hosting",
    value: "100% X Videos",
    dot: "bg-[#FF5A36]",
  },
  {
    label: "Installs",
    value: "Zero Downloads",
    dot: "bg-[#2563EB]",
  },
  {
    label: "Platforms",
    value: "Win · Mac · Linux · iOS · Android",
    dot: "bg-[#059669]",
  },
  {
    label: "Model",
    value: "Qwen3-1.7B (q4f16)",
    dot: "bg-[#7C3AED]",
  },
];

export default function HomePage() {
  return (
    <div className="min-h-screen bg-[#FAF8F4] text-[#12141A] flex flex-col relative overflow-x-hidden">
      {/* Bright Sunlit Header with Pinned X Profile */}
      <header className="sticky top-0 z-40 border-b border-[#E6E1D8] bg-[#FAF8F4]/90 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-15 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-[#FF5A36] via-[#2563EB] to-[#059669] flex items-center justify-center shadow-sm shrink-0">
              <span className="font-mono-tech text-[11px] font-bold text-white tracking-tighter">
                VS
              </span>
            </div>
            <div className="flex items-baseline gap-1.5 truncate">
              <span className="font-serif-display text-2xl sm:text-[26px] leading-none tracking-tight text-[#12141A]">
                VideoShards<span className="italic text-[#2563EB]">LLM</span>
              </span>
            </div>
          </div>

          <nav className="flex items-center gap-3 sm:gap-5 shrink-0">
            <a
              href="#how-it-works"
              className="hidden md:inline-block text-xs font-medium text-[#5A5F6D] hover:text-[#12141A] transition"
            >
              How it works
            </a>
            <Link
              href="/embed?manifest=prod"
              className="hidden sm:inline-block text-xs font-semibold text-[#2563EB] hover:text-[#1D4ED8] transition"
            >
              Launch AI
            </Link>
            <a
              href="https://x.com/besiktaspokemon"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#12141A] hover:bg-[#2563EB] text-white font-mono-tech text-[11px] font-medium transition shadow-sm"
            >
              <XMarkIcon className="w-3 h-3" />
              <span>@besiktaspokemon</span>
            </a>
          </nav>
        </div>
      </header>

      <main className="flex-1">
        {/* Bright Editorial Hero with Bespoke Colorful Artwork */}
        <section className="relative studio-dots border-b border-[#E6E1D8]">
          <div className="max-w-6xl mx-auto px-4 sm:px-6 py-10 sm:py-16 lg:py-20 grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12 items-center">
            {/* Left Copy Column */}
            <div className="lg:col-span-6 space-y-6">
              <div className="inline-flex flex-wrap items-center gap-2 px-3 py-1 rounded-full bg-white border border-[#E6E1D8] shadow-xs text-[11px] font-medium text-[#12141A]">
                <span className="w-2 h-2 rounded-full bg-[#059669]" />
                <span>Zero Installs</span>
                <span className="text-[#D4CFC5]">•</span>
                <span>Hosted on X Videos</span>
                <span className="text-[#D4CFC5]">•</span>
                <span className="text-[#2563EB] font-mono-tech">Qwen3-1.7B</span>
              </div>

              <h1 className="font-serif-display text-4xl sm:text-6xl lg:text-[64px] leading-[1.0] tracking-tight text-[#12141A]">
                An AI that lives
                <span className="block italic bg-gradient-to-r from-[#FF5A36] via-[#2563EB] to-[#7C3AED] bg-clip-text text-transparent pb-1">
                  inside X videos.
                </span>
              </h1>

              <p className="text-sm sm:text-base text-[#5A5F6D] leading-relaxed max-w-xl">
                <strong className="text-[#12141A] font-semibold">
                  VideoShardsLLM
                </strong>{" "}
                runs{" "}
                <strong className="text-[#12141A] font-semibold">
                  Qwen3-1.7B
                </strong>{" "}
                directly from X video hosting — no app install, no files
                downloaded to your computer or phone, and no external AI server.
                Click play on desktop or mobile and your browser turns video
                frames into live intelligence.
              </p>

              {/* Primary CTA Buttons (Qwen3-1.7B only) */}
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <Link
                  href="/embed?manifest=prod"
                  className="group inline-flex items-center gap-2.5 px-6 py-3.5 rounded-2xl bg-[#2563EB] hover:bg-[#1D4ED8] text-white font-semibold text-sm transition shadow-md shadow-[#2563EB]/20"
                >
                  <span>Launch Qwen3-1.7B</span>
                  <span className="transition-transform group-hover:translate-x-1">
                    →
                  </span>
                </Link>
                <a
                  href="#how-it-works"
                  className="inline-flex items-center gap-2 px-5 py-3.5 rounded-2xl bg-white hover:bg-[#F3EFE8] border border-[#E6E1D8] text-[#12141A] font-medium text-sm transition"
                >
                  See How It Works
                </a>
              </div>

              {/* Pinned Creator Attribution */}
              <div className="pt-2 flex flex-wrap items-center gap-3 text-xs text-[#5A5F6D]">
                <span>Created by</span>
                <a
                  href="https://x.com/besiktaspokemon"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-white border border-[#E6E1D8] hover:border-[#2563EB] text-[#12141A] hover:text-[#2563EB] font-mono-tech text-[11px] font-medium transition"
                >
                  <XMarkIcon className="w-3 h-3" />
                  <span>x.com/besiktaspokemon</span>
                </a>
              </div>
            </div>

            {/* Right Bespoke Bright Artwork Card */}
            <div className="lg:col-span-6">
              <div className="relative rounded-3xl border border-[#E6E1D8] bg-white p-2.5 shadow-xl shadow-[#12141A]/5">
                <div className="relative overflow-hidden rounded-2xl aspect-video bg-[#FAF8F4]">
                  <img
                    src="/art/hero-videoshards.png"
                    alt="VideoShardsLLM — colorful sunlit illustration of cinema film dissolving into a crystal prism neural network"
                    className="w-full h-full object-cover"
                  />
                  {/* Subtle animated cobalt optical scanline */}
                  <div className="pointer-events-none absolute inset-y-0 left-0 w-20 bg-gradient-to-r from-transparent via-[#2563EB]/20 to-transparent animate-scan-h">
                    <div className="w-[1.5px] h-full mx-auto bg-[#2563EB]/80" />
                  </div>
                </div>

                <div className="mt-2.5 px-2 pb-0.5 flex flex-wrap items-center justify-between gap-2 font-mono-tech text-[10px] text-[#5A5F6D]">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2 h-2 rounded-full bg-[#FF5A36]" />
                    FIG 01 · X VIDEO WEIGHT STREAM
                  </span>
                  <span className="text-[#2563EB] font-semibold">
                    1080p LUMA → WEBGPU
                  </span>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Colorful 35mm Film Strip Divider */}
        <LumaFilmStrip />

        {/* Platform & Highlights Strip */}
        <section className="border-b border-[#E6E1D8] bg-white">
          <div className="max-w-6xl mx-auto px-4 sm:px-6 py-5 grid grid-cols-2 lg:grid-cols-4 gap-4">
            {HIGHLIGHTS.map((item) => (
              <div
                key={item.label}
                className="flex items-start gap-2.5 p-2 rounded-xl"
              >
                <span
                  className={`w-2.5 h-2.5 rounded-full mt-1 shrink-0 ${item.dot}`}
                />
                <div className="min-w-0">
                  <div className="font-mono-tech text-[10px] uppercase tracking-wider text-[#5A5F6D]">
                    {item.label}
                  </div>
                  <div className="text-xs sm:text-sm font-semibold text-[#12141A] truncate">
                    {item.value}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* How It Works — 4 Colorful Animated Vector Plates */}
        <section
          id="how-it-works"
          className="max-w-6xl mx-auto px-4 sm:px-6 py-14 sm:py-20 space-y-10 scroll-mt-16"
        >
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
            <div className="space-y-2">
              <div className="inline-flex items-center gap-2 font-mono-tech text-[11px] uppercase tracking-widest text-[#2563EB] font-semibold">
                <span className="w-5 h-[2px] bg-[#2563EB]" />
                <span>How It Works</span>
              </div>
              <h2 className="font-serif-display text-3xl sm:text-5xl tracking-tight text-[#12141A]">
                From X Video Stream to{" "}
                <span className="italic text-[#FF5A36]">Live AI</span>
              </h2>
            </div>
            <p className="text-xs sm:text-sm text-[#5A5F6D] max-w-md leading-relaxed">
              Four transparent steps explain how Qwen3-1.7B streams directly
              from X videos with zero external model servers and works across
              desktop &amp; mobile browsers.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {PIPELINE_STAGES.map(
              ({ num, tag, badgeClass, cardBorder, title, summary, Illustration }) => (
                <article
                  key={num}
                  className={`rounded-3xl border border-[#E6E1D8] ${cardBorder} bg-white shadow-sm hover:shadow-md transition duration-200 overflow-hidden flex flex-col justify-between`}
                >
                  <div className="border-b border-[#EFECE4] bg-[#FAF8F4]/70 p-4">
                    <div className="flex items-center justify-between gap-2 mb-2">
                      <span
                        className={`font-mono-tech text-[10px] font-semibold px-2.5 py-0.5 rounded-full border ${badgeClass}`}
                      >
                        STEP {num}
                      </span>
                      <span className="font-mono-tech text-[10px] text-[#5A5F6D] tracking-wide">
                        {tag}
                      </span>
                    </div>
                    <Illustration className="w-full h-32" />
                  </div>

                  <div className="p-5 sm:p-6 space-y-2">
                    <h3 className="font-serif-display text-2xl text-[#12141A] leading-snug">
                      {title}
                    </h3>
                    <p className="text-xs sm:text-sm text-[#5A5F6D] leading-relaxed">
                      {summary}
                    </p>
                  </div>
                </article>
              )
            )}
          </div>
        </section>

        {/* Pinned Creator Banner */}
        <section className="max-w-6xl mx-auto px-4 sm:px-6 pb-16">
          <div className="rounded-3xl border border-[#E6E1D8] bg-gradient-to-r from-[#FFF5F2] via-white to-[#EFF6FF] p-6 sm:p-8 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-5 shadow-sm">
            <div className="space-y-1.5">
              <div className="font-mono-tech text-[10px] uppercase tracking-widest text-[#FF5A36] font-semibold">
                Creator Profile
              </div>
              <h3 className="font-serif-display text-2xl sm:text-3xl text-[#12141A]">
                Follow VideoShardsLLM &amp; live X Player Card drops
              </h3>
              <p className="font-mono-tech text-xs text-[#5A5F6D]">
                https://x.com/besiktaspokemon
              </p>
            </div>

            <a
              href="https://x.com/besiktaspokemon"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-[#12141A] hover:bg-[#2563EB] text-white font-semibold text-xs transition shrink-0 shadow-sm"
            >
              <XMarkIcon className="w-3.5 h-3.5" />
              <span>Follow @besiktaspokemon</span>
            </a>
          </div>
        </section>
      </main>

      <footer className="border-t border-[#E6E1D8] bg-white py-5">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-[#5A5F6D]">
          <span className="font-mono-tech text-[11px]">
            VideoShardsLLM · Qwen3-1.7B Hosted on X Videos
          </span>
          <a
            href="https://x.com/besiktaspokemon"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-[#12141A] hover:text-[#2563EB] font-mono-tech text-[11px] font-medium transition"
          >
            <XMarkIcon className="w-3 h-3" />
            <span>x.com/besiktaspokemon</span>
          </a>
        </div>
      </footer>
    </div>
  );
}
