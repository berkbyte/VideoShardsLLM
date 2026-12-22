import { StaticGallery } from "@/components/StaticGallery";

export const metadata = {
  title: "Static Gallery — VideoShardsLLM Museum",
  description:
    "Museum archive of H.264 video-hosted LLM weights on X (Qwen3-4B-Instruct 4K & Qwen3-1.7B 1080p).",
};

export default function GalleryPage() {
  return <StaticGallery />;
}
