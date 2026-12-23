import type { Metadata } from "next";
import { SiteHeader } from "@/components/SiteHeader";

export const metadata: Metadata = {
  title: "How It Works — VideoShardsLLM",
  description:
    "How VideoShardsLLM stores multi-gigabyte LLMs inside lossy X videos and decodes them bit-exact on your browser GPU with zero model servers.",
};

const PIPELINE_STEPS = [
  {
    num: "01",
    title: "Byte-Shuffled Tensor Compression (VS2Z)",
    color: "text-[#2563EB] bg-[#EFF6FF] border-[#2563EB]/25",
    body: "Quantized ONNX weights (Gemma 4 E2B QAT or Qwen3-4B) are split into 256 KB blocks, byte-transposed across 2-byte/4-byte lanes so high-entropy mantissas and low-entropy exponents align, and deflated — shrinking multi-gigabyte weights by ~16–17% losslessly.",
  },
  {
    num: "02",
    title: "Concatenated QC-IRA-LDPC + Reed-Solomon FEC",
    color: "text-[#059669] bg-[#ECFDF5] border-[#059669]/25",
    body: "The compressed stream is sliced into 18-frame (3-second HLS fMP4) independent Super-Blocks. Each Super-Block is protected by outer erasure-guided RS(255, 245) + inner Z=64 QC-IRA-LDPC(128, 88) and algebraically coprime-interleaved so H.264 quantization bursts spread uniformly.",
  },
  {
    num: "03",
    title: "4K 4×4 Gray PAM-8 Video Modulation",
    color: "text-[#7C3AED] bg-[#F5F3FF] border-[#7C3AED]/25",
    body: "Bits are PRNG-whitened and mapped to 8 luma amplitude levels across 4×4 pixel blocks at 3840×2160 @ 6 fps (124.65 KB payload/frame = 747.9 KB/s), framed by an alternating black/white calibration border to absorb affine brightness/contrast drift from X's H.264 transcoder.",
  },
  {
    num: "04",
    title: "In-Browser WebCodecs + Chunked WebGPU WGSL Decoder",
    color: "text-[#D97706] bg-[#FFFBEB] border-[#D97706]/25",
    body: "Your browser streams 4K HLS .m4s segments directly from video.twimg.com, decodes frames via hardware WebCodecs into zero-copy GPUExternalTexture, runs chunked WebGPU WGSL Normalized Min-Sum LDPC with adaptive iteration retry, verifies every byte bit-exact against SHA-256, and writes ONNX files into OPFS.",
  },
  {
    num: "05",
    title: "Zero-Server Local WebGPU Inference (OPFS)",
    color: "text-[#0F766E] bg-[#F0FDFA] border-[#0F766E]/25",
    body: "A fetch() interceptor inside the inference Web Worker serves every model file straight from your browser's Origin Private File System (OPFS) into Transformers.js v4 on WebGPU. Zero external model servers, zero runtime Hugging Face requests, and instant reloads once cached.",
  },
];

const ALL_LINKS = [
  {
    category: "Live App & Gallery",
    items: [
      {
        label: "VideoShardsLLM Studio (Launch Models)",
        href: "/",
        desc: "Stream and run Gemma 4 E2B, Qwen3-4B, or Qwen3-1.7B directly in your browser.",
        external: false,
      },
      {
        label: "Static Gallery (Video Museum)",
        href: "/gallery",
        desc: "Inspect and play the real encoded X videos for every hosted model.",
        external: false,
      },
    ],
  },
  {
    category: "Live Hosted Models on X",
    items: [
      {
        label: "Google Gemma 4 E2B Instruct (QAT) — 1 × 4K X Video",
        href: "https://x.com/besiktaspokemon/status/2135858378761273791",
        desc: "2.42 GiB multimodal (Text + Vision + Audio) in one 47m 24s 4K H.264 video (946 Super-Blocks).",
        external: true,
      },
      {
        label: "Qwen3-4B-Instruct — 1 × 4K X Video",
        href: "https://x.com/besiktaspokemon/status/2135162400349262301",
        desc: "2.70 GiB 4-billion-parameter LLM in one 52m 48s 4K H.264 video (1,056 Super-Blocks).",
        external: true,
      },
      {
        label: "Qwen3-1.7B (v1 Original) — 28 × 1080p X Replies",
        href: "https://x.com/besiktaspokemon/status/2134327925553971459",
        desc: "The original 1080p proof-of-concept thread across 28 video replies (470,486 frames).",
        external: true,
      },
    ],
  },
  {
    category: "Research Paper & Source Code",
    items: [
      {
        label: "Technical Paper on alphaXiv",
        href: "https://www.alphaxiv.org/abs/2612.videoshardsllm",
        desc: "Full Shannon capacity analysis, PAM-8 / PAS-12 benchmarks, and WDDM WebGPU scheduling findings.",
        external: true,
      },
      {
        label: "Zenodo Archival DOI (10.5281/zenodo.25432887)",
        href: "https://doi.org/10.5281/zenodo.25432887",
        desc: "Permanent academic citation record for VideoShardsLLM.",
        external: true,
      },
      {
        label: "Open-Source Repository on GitHub",
        href: "https://github.com/berkbyte/VideoShardsLLM",
        desc: "Full Python encoder, WebGPU WGSL QC-LDPC compute shader, OPFS streaming runtime, and Next.js UI.",
        external: true,
      },
      {
        label: "Author on X (@besiktaspokemon)",
        href: "https://x.com/besiktaspokemon",
        desc: "Follow new model uploads, codec updates, and live demos.",
        external: true,
      },
    ],
  },
];

export default function HowItWorksPage() {
  return (
    <div className="min-h-screen bg-[#FAF8F4] text-[#14171F] flex flex-col">
      <SiteHeader activeTab="how-it-works" />

      <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-8 sm:px-6 space-y-8">
        {/* Hero */}
        <section className="rounded-2xl border border-[#E5E0D5] bg-white p-6 sm:p-8 shadow-sm">
          <div className="inline-flex items-center gap-2 rounded-full border border-[#2563EB]/25 bg-[#EFF6FF] px-3 py-1 text-xs font-semibold text-[#2563EB]">
            Architecture · Codec · All Project Links
          </div>
          <h1 className="mt-3 text-2xl sm:text-4xl font-extrabold tracking-tight text-[#14171F]">
            How VideoShardsLLM turns X videos into a zero-server AI host
          </h1>
          <p className="mt-3 max-w-3xl text-sm sm:text-base leading-relaxed text-[#4B5563]">
            Social-media video platforms aggressively re-encode every upload with lossy H.264 compression.
            VideoShardsLLM treats X&apos;s 4K video CDN (<code className="rounded bg-[#FAF8F4] px-1.5 py-0.5 font-mono text-xs">video.twimg.com</code>) as a noisy communications channel, using soft-decision PAM-8 modulation, WebGPU QC-IRA-LDPC error correction, and Reed-Solomon verification to recover multi-gigabyte neural network weights <strong>100% bit-for-bit</strong> right inside your browser.
          </p>
          <div className="mt-5 flex flex-wrap gap-2.5">
            <a
              href="/"
              className="rounded-xl bg-[#2563EB] px-4 py-2.5 text-xs font-bold text-white hover:bg-[#1D4ED8] transition"
            >
              Launch a Model in Studio →
            </a>
            <a
              href="https://www.alphaxiv.org/abs/2612.videoshardsllm"
              target="_blank"
              rel="noreferrer"
              className="rounded-xl border border-[#E5E0D5] bg-[#FAF8F4] px-4 py-2.5 text-xs font-bold text-[#14171F] hover:border-[#2563EB] hover:text-[#2563EB] transition"
            >
              Read Paper (alphaXiv) ↗
            </a>
            <a
              href="https://github.com/berkbyte/VideoShardsLLM"
              target="_blank"
              rel="noreferrer"
              className="rounded-xl border border-[#E5E0D5] bg-[#FAF8F4] px-4 py-2.5 text-xs font-bold text-[#14171F] hover:border-[#14171F] transition"
            >
              View Source on GitHub ↗
            </a>
          </div>
        </section>

        {/* Step-by-step Architecture */}
        <section className="space-y-3">
          <h2 className="text-lg font-extrabold tracking-tight text-[#14171F]">
            End-to-End Signal → LLM Pipeline
          </h2>
          <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
            {PIPELINE_STEPS.map((step) => (
              <div
                key={step.num}
                className="rounded-2xl border border-[#E5E0D5] bg-white p-5 shadow-2xs"
              >
                <div className="flex items-center gap-2.5">
                  <span
                    className={`rounded-lg border px-2 py-0.5 font-mono text-xs font-bold ${step.color}`}
                  >
                    {step.num}
                  </span>
                  <h3 className="text-sm font-bold text-[#14171F]">{step.title}</h3>
                </div>
                <p className="mt-2.5 text-xs leading-relaxed text-[#4B5563]">{step.body}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Codec Comparison Table */}
        <section className="rounded-2xl border border-[#E5E0D5] bg-white p-5 sm:p-6 shadow-sm overflow-x-auto">
          <h2 className="text-lg font-extrabold tracking-tight text-[#14171F] mb-3">
            Live Hosted Models &amp; Codec Comparison
          </h2>
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-[#E5E0D5] text-[#6B7280] uppercase text-[10px]">
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4">Codec</th>
                <th className="py-2 pr-4">Video Format</th>
                <th className="py-2 pr-4">Payload / Frame</th>
                <th className="py-2 pr-4">Modalities</th>
                <th className="py-2">Integrity</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F3F0E8] text-[#14171F]">
              <tr>
                <td className="py-2.5 pr-4 font-bold">Gemma 4 E2B Instruct (QAT)</td>
                <td className="py-2.5 pr-4 font-mono">v2-4K PAM-8 + LDPC</td>
                <td className="py-2.5 pr-4">1 × 47m 4K Video (8.44 GB)</td>
                <td className="py-2.5 pr-4 font-mono">124.65 KB</td>
                <td className="py-2.5 pr-4">Text · Vision · Audio</td>
                <td className="py-2.5 font-semibold text-[#059669]">SHA-256 Bit-Exact ✓</td>
              </tr>
              <tr>
                <td className="py-2.5 pr-4 font-bold">Qwen3-4B-Instruct</td>
                <td className="py-2.5 pr-4 font-mono">v2-4K PAM-8 + LDPC</td>
                <td className="py-2.5 pr-4">1 × 52m 4K Video (9.25 GB)</td>
                <td className="py-2.5 pr-4 font-mono">124.65 KB</td>
                <td className="py-2.5 pr-4">Text</td>
                <td className="py-2.5 font-semibold text-[#059669]">SHA-256 Bit-Exact ✓</td>
              </tr>
              <tr>
                <td className="py-2.5 pr-4 font-bold">Qwen3-1.7B</td>
                <td className="py-2.5 pr-4 font-mono">v1 8×8 Luma + RS</td>
                <td className="py-2.5 pr-4">28 × 1080p Reply Videos</td>
                <td className="py-2.5 pr-4 font-mono">2.99 KB</td>
                <td className="py-2.5 pr-4">Text</td>
                <td className="py-2.5 font-semibold text-[#059669]">SHA-256 Bit-Exact ✓</td>
              </tr>
            </tbody>
          </table>
        </section>

        {/* All Project Links Directory */}
        <section className="space-y-4">
          <h2 className="text-lg font-extrabold tracking-tight text-[#14171F]">
            All Project Links &amp; Live Sources
          </h2>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {ALL_LINKS.map((group) => (
              <div
                key={group.category}
                className="rounded-2xl border border-[#E5E0D5] bg-white p-4 shadow-2xs flex flex-col gap-3"
              >
                <div className="text-xs font-bold uppercase tracking-wider text-[#6B7280]">
                  {group.category}
                </div>
                <div className="flex flex-col gap-2.5">
                  {group.items.map((link) => (
                    <a
                      key={link.href}
                      href={link.href}
                      target={link.external ? "_blank" : undefined}
                      rel={link.external ? "noreferrer" : undefined}
                      className="group rounded-xl border border-[#E5E0D5] bg-[#FAF8F4]/70 p-3 hover:border-[#2563EB] hover:bg-[#EFF6FF]/40 transition"
                    >
                      <div className="text-xs font-bold text-[#14171F] group-hover:text-[#2563EB] flex items-center justify-between gap-1">
                        <span>{link.label}</span>
                        <span className="shrink-0">{link.external ? "↗" : "→"}</span>
                      </div>
                      <p className="mt-1 text-[11px] leading-relaxed text-[#4B5563]">{link.desc}</p>
                    </a>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}
