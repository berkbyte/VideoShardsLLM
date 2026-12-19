import type { Metadata } from "next";
import Link from "next/link";
import { XMarkIcon } from "@/components/ArtVectors";

interface CardPageProps {
  params: Promise<{ manifestId: string }>;
}

export function generateStaticParams() {
  return [{ manifestId: "prod" }];
}

function getBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_SITE_URL) {
    return process.env.NEXT_PUBLIC_SITE_URL.replace(/\/+$/, "");
  }
  if (process.env.VERCEL_URL) {
    return `https://${process.env.VERCEL_URL}`;
  }
  return "http://localhost:3000";
}

export async function generateMetadata({
  params,
}: CardPageProps): Promise<Metadata> {
  const { manifestId } = await params;
  const baseUrl = getBaseUrl();
  const decodedId = decodeURIComponent(manifestId);
  const playerUrl = `${baseUrl}/embed?manifest=${encodeURIComponent(decodedId)}`;
  const imageUrl = `${baseUrl}/card-preview.png`;

  return {
    title: `VideoShardsLLM · Qwen3-1.7B Hosted on X Videos (${decodedId})`,
    description:
      "No installs, no downloads, no external AI server. Qwen3-1.7B streams directly from X videos via WebCodecs and runs right in your browser.",
    other: {
      "twitter:card": "player",
      "twitter:title": `VideoShardsLLM — AI Stored Inside X Videos`,
      "twitter:description":
        "Zero installs. Streams Qwen3-1.7B directly from X videos and runs in your browser on desktop & mobile.",
      "twitter:image": imageUrl,
      "twitter:player": playerUrl,
      "twitter:player:width": "640",
      "twitter:player:height": "480",
    },
  };
}

export default async function CardPage({ params }: CardPageProps) {
  const { manifestId } = await params;
  const decodedId = decodeURIComponent(manifestId);
  const embedHref = `/embed?manifest=${encodeURIComponent(decodedId)}`;

  return (
    <main className="min-h-screen bg-[#FAF8F4] text-[#12141A] flex flex-col items-center justify-center p-5 gap-6 studio-dots">
      <div className="text-center space-y-2">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white border border-[#E6E1D8] font-mono-tech text-[10px] uppercase tracking-wider text-[#2563EB] font-semibold">
          twitter:card=&quot;player&quot; · 640 × 480
        </div>
        <h1 className="font-serif-display text-3xl sm:text-4xl tracking-tight">
          VideoShards<span className="italic text-[#2563EB]">LLM</span> Player Card
        </h1>
        <p className="text-xs sm:text-sm text-[#5A5F6D]">
          Share this URL on X to render the interactive Qwen3-1.7B Player Card.
        </p>
      </div>

      <div className="w-[640px] max-w-full rounded-3xl border border-[#E6E1D8] bg-white p-5 flex flex-col items-center gap-4 text-center shadow-lg shadow-[#12141A]/5">
        <img
          src="/card-preview.png"
          alt="VideoShardsLLM X Player Card Cover Artwork"
          className="w-full rounded-2xl border border-[#EFECE4]"
        />
        <p className="text-xs text-[#5A5F6D] leading-relaxed max-w-lg">
          The <code className="font-mono-tech text-[#12141A]">/embed</code> route
          streams Qwen3-1.7B directly from X videos with CSP{" "}
          <code className="font-mono-tech text-[#12141A]">frame-ancestors</code>{" "}
          configured for <code className="font-mono-tech text-[#12141A]">x.com</code>{" "}
          and <code className="font-mono-tech text-[#12141A]">twitter.com</code>.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-3">
          <Link
            href={embedHref}
            className="px-5 py-2.5 rounded-xl bg-[#2563EB] hover:bg-[#1D4ED8] text-white font-semibold text-xs transition shadow-sm"
          >
            Launch Qwen3-1.7B →
          </Link>
          <a
            href="https://x.com/besiktaspokemon"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-[#12141A] hover:bg-[#2563EB] text-white font-mono-tech text-xs transition"
          >
            <XMarkIcon className="w-3 h-3" />
            <span>@besiktaspokemon</span>
          </a>
        </div>
      </div>
    </main>
  );
}
