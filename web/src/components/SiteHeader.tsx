"use client";

import React from "react";
import { XMarkIcon } from "@/components/ArtVectors";

interface SiteHeaderProps {
  activeTab: "studio" | "how-it-works" | "gallery";
}

export function SiteHeader({ activeTab }: SiteHeaderProps) {
  const navTabClass = (isActive: boolean) =>
    isActive
      ? "rounded-lg border border-[#2563EB]/35 bg-[#EFF6FF] px-2.5 py-1.5 text-[#1D4ED8] font-semibold transition"
      : "rounded-lg border border-[#E5E0D5] bg-white px-2.5 py-1.5 text-[#374151] hover:border-[#2563EB]/45 hover:text-[#2563EB] transition";

  return (
    <header className="sticky top-0 z-30 border-b border-[#E5E0D5] bg-[#FAF8F4]">
      <div className="mx-auto flex min-h-14 max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-2 sm:px-6">
        <a href="/" className="flex items-center gap-2.5 group">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#14171F] text-white group-hover:bg-[#2563EB] transition">
            <XMarkIcon className="h-4 w-4" />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="font-bold tracking-tight text-base text-[#14171F]">
              VideoShardsLLM
            </span>
            <span className="hidden md:inline-block rounded-full bg-[#ECFDF5] border border-[#059669]/25 px-2 py-0.5 text-[11px] font-medium text-[#059669]">
              Zero Model Servers · Local WebGPU
            </span>
          </div>
        </a>

        <nav className="flex flex-wrap items-center gap-1.5 sm:gap-2 text-xs font-medium">
          <a href="/" className={navTabClass(activeTab === "studio")}>
            Studio
          </a>
          <a href="/how-it-works" className={navTabClass(activeTab === "how-it-works")}>
            How It Works
          </a>
          <a href="/gallery" className={navTabClass(activeTab === "gallery")}>
            Static Gallery
          </a>
          <a
            href="https://www.alphaxiv.org/abs/2612.videoshardsllm"
            target="_blank"
            rel="noreferrer"
            className="hidden sm:inline-block rounded-lg border border-[#E5E0D5] bg-white px-2.5 py-1.5 text-[#374151] hover:border-[#2563EB]/50 hover:text-[#2563EB] transition"
          >
            Paper ↗
          </a>
          <a
            href="https://github.com/berkbyte/VideoShardsLLM"
            target="_blank"
            rel="noreferrer"
            className="hidden sm:inline-block rounded-lg border border-[#E5E0D5] bg-white px-2.5 py-1.5 text-[#374151] hover:border-[#14171F]/50 hover:text-[#14171F] transition"
          >
            GitHub ↗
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
  );
}
