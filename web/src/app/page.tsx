import type { Metadata } from "next";
import { VideoShardsStudio } from "@/components/VideoShardsStudio";

const SITE_URL = (
  process.env.NEXT_PUBLIC_SITE_URL ||
  (process.env.VERCEL_PROJECT_PRODUCTION_URL
    ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}`
    : process.env.VERCEL_URL
    ? `https://${process.env.VERCEL_URL}`
    : "https://videoshardsllm.pages.dev")
).replace(/\/+$/, "");

export const metadata: Metadata = {
  title: "VideoShardsLLM — AI Models Stored Inside X Videos",
  description:
    "Zero model servers, zero installs. Stream Google Gemma 4 E2B (4K v2), Qwen3-4B (4K v2), or Qwen3-1.7B (1080p v1) straight from X videos via WebCodecs and run locally on your browser's WebGPU.",
  openGraph: {
    type: "website",
    url: SITE_URL,
    siteName: "VideoShardsLLM",
    title: "VideoShardsLLM — AI Models Stored Inside X Videos",
    description:
      "Zero model servers. Stream Qwen3-4B (1 single 4K X video) or Qwen3-1.7B directly from X videos via WebCodecs and run locally on WebGPU.",
    images: [
      {
        url: `${SITE_URL}/card-preview.png`,
        width: 1200,
        height: 675,
        alt: "VideoShardsLLM — AI Models Stored Inside X Videos",
      },
    ],
  },
  other: {
    "twitter:card": "player",
    "twitter:site": "@besiktaspokemon",
    "twitter:creator": "@besiktaspokemon",
    "twitter:title": "VideoShardsLLM — AI Models Stored Inside X Videos",
    "twitter:description":
      "Zero model servers. Stream Qwen3-4B or Qwen3-1.7B straight from X videos via WebCodecs and run locally on WebGPU.",
    "twitter:image": `${SITE_URL}/card-preview.png`,
    "twitter:image:alt": "VideoShardsLLM — AI Models Stored Inside X Videos",
    "twitter:player": `${SITE_URL}/embed?manifest=prod`,
    "twitter:player:width": "640",
    "twitter:player:height": "480",
  },
};

export default function HomePage() {
  return <VideoShardsStudio />;
}
