"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import type { ChatAttachment, ChatMessage } from "@/lib/types";

interface ChatWorkspaceProps {
  modelName: string;
  supportsVision: boolean;
  supportsAudio: boolean;
  device: "webgpu" | "wasm" | null;
  gpuName: string | null;
  isIntegratedGpu: boolean;
  opfsFilesServed: number;
  warningMsg: string | null;
  messages: ChatMessage[];
  isGenerating: boolean;
  tokensPerSec: number;
  starterPrompts: string[];
  onSend: (text: string, attachments: ChatAttachment[]) => void;
  onStop: () => void;
  onClearChat: () => void;
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadDataUrl(dataUrl: string, filename: string) {
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

async function decodeAudioTo16kMono(file: File): Promise<Float32Array> {
  const ab = await file.arrayBuffer();
  const audioCtx = new AudioContext({ sampleRate: 16000 });
  try {
    const decoded = await audioCtx.decodeAudioData(ab.slice(0));
    // Mix down to mono
    const len = decoded.length;
    const mono = new Float32Array(len);
    const channels = decoded.numberOfChannels;
    for (let ch = 0; ch < channels; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        mono[i] += data[i] / channels;
      }
    }
    // Cap at 30 seconds (480k samples) to stay safe on browser VRAM
    return mono.length > 16000 * 30 ? mono.slice(0, 16000 * 30) : mono;
  } finally {
    await audioCtx.close().catch(() => {});
  }
}

function parseMessageSegments(content: string): Array<
  | { type: "text"; value: string }
  | { type: "code"; lang: string; value: string }
  | { type: "data-image"; src: string }
> {
  const segments: Array<
    | { type: "text"; value: string }
    | { type: "code"; lang: string; value: string }
    | { type: "data-image"; src: string }
  > = [];

  const codeRegex = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  const pushTextOrMedia = (txt: string) => {
    if (!txt) return;
    const imgRegex = /!\[[^\]]*\]\((data:image\/[^)]+)\)/g;
    let imgLast = 0;
    let imgMatch: RegExpExecArray | null;
    while ((imgMatch = imgRegex.exec(txt)) !== null) {
      if (imgMatch.index > imgLast) {
        segments.push({ type: "text", value: txt.slice(imgLast, imgMatch.index) });
      }
      segments.push({ type: "data-image", src: imgMatch[1] });
      imgLast = imgMatch.index + imgMatch[0].length;
    }
    if (imgLast < txt.length) {
      segments.push({ type: "text", value: txt.slice(imgLast) });
    }
  };

  while ((match = codeRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      pushTextOrMedia(content.slice(lastIndex, match.index));
    }
    segments.push({
      type: "code",
      lang: match[1] || "txt",
      value: match[2].replace(/\n$/, ""),
    });
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < content.length) {
    pushTextOrMedia(content.slice(lastIndex));
  }

  return segments;
}

export function ChatWorkspace({
  modelName,
  supportsVision,
  supportsAudio,
  device,
  gpuName,
  isIntegratedGpu,
  opfsFilesServed,
  warningMsg,
  messages,
  isGenerating,
  tokensPerSec,
  starterPrompts,
  onSend,
  onStop,
  onClearChat,
}: ChatWorkspaceProps) {
  const [input, setInput] = useState("");
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
  const [attachErr, setAttachErr] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [userScrolledUp, setUserScrolledUp] = useState(false);

  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const audioInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  // Track whether user is near bottom of the INNER chat container (never hijacks page scroll!)
  const handleScroll = useCallback(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setUserScrolledUp(distFromBottom > 72);
  }, []);

  // Only scroll the INNER container when user is already at the bottom
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el || userScrolledUp) return;
    el.scrollTop = el.scrollHeight;
  }, [messages, userScrolledUp]);

  const jumpToBottom = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    setUserScrolledUp(false);
  };

  const addFiles = useCallback(
    async (files: FileList | File[]) => {
      setAttachErr(null);
      const list = Array.from(files);
      const next: ChatAttachment[] = [];

      for (const file of list) {
        const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
        if (file.type.startsWith("image/")) {
          if (!supportsVision) {
            setAttachErr(`${modelName} is text-only. Switch to Gemma 4 E2B for image input.`);
            continue;
          }
          const dataUrl = await new Promise<string>((res, rej) => {
            const r = new FileReader();
            r.onload = () => res(String(r.result || ""));
            r.onerror = () => rej(new Error("Failed to read image"));
            r.readAsDataURL(file);
          });
          next.push({
            id,
            kind: "image",
            name: file.name,
            mimeType: file.type,
            size: file.size,
            dataUrl,
          });
        } else if (file.type.startsWith("audio/")) {
          if (!supportsAudio) {
            setAttachErr(`${modelName} does not support audio. Switch to Gemma 4 E2B for audio input.`);
            continue;
          }
          try {
            const [pcm, dataUrl] = await Promise.all([
              decodeAudioTo16kMono(file),
              new Promise<string>((res, rej) => {
                const r = new FileReader();
                r.onload = () => res(String(r.result || ""));
                r.onerror = () => rej(new Error("Failed to read audio"));
                r.readAsDataURL(file);
              }),
            ]);
            next.push({
              id,
              kind: "audio",
              name: file.name,
              mimeType: file.type,
              size: file.size,
              dataUrl,
              audioPcm: pcm,
            });
          } catch {
            setAttachErr(`Could not decode audio file "${file.name}". Try WAV or MP3.`);
          }
        } else {
          // Treat as text/code file (bounded to 12KB)
          const rawText = await file.text();
          const trimmed =
            rawText.length > 12000
              ? `${rawText.slice(0, 12000)}\n... [truncated to 12 KB for local context window]`
              : rawText;
          next.push({
            id,
            kind: "text",
            name: file.name,
            mimeType: file.type || "text/plain",
            size: file.size,
            textContent: trimmed,
          });
        }
      }

      if (next.length > 0) {
        setAttachments((prev) => [...prev, ...next]);
      }
    },
    [modelName, supportsAudio, supportsVision]
  );

  const handleSubmit = (overrideText?: string) => {
    const text = (overrideText ?? input).trim();
    if ((!text && attachments.length === 0) || isGenerating) return;
    setUserScrolledUp(false);
    onSend(text || (attachments[0]?.kind === "image" ? "Describe this image." : "Analyze the attached file."), attachments);
    setInput("");
    setAttachments([]);
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  };

  const handleCopy = (key: string, text: string) => {
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedKey(key);
    setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1500);
  };

  return (
    <div className="flex flex-1 flex-col overflow-hidden bg-white">
      {warningMsg && (
        <div className="border-b border-[#FDE68A] bg-[#FFFBEB] px-4 py-2 text-xs text-[#92400E]">
          {warningMsg}
        </div>
      )}
      {device === "webgpu" && isIntegratedGpu && (
        <div className="border-b border-[#BFDBFE] bg-[#EFF6FF] px-4 py-2 text-[11px] text-[#1E40AF]">
          Running on integrated GPU ({gpuName || "iGPU"}). On a dual-GPU Windows laptop, set Chrome/Edge to{" "}
          <strong>High Performance</strong> in <em>Windows Settings → System → Display → Graphics</em> to unlock your discrete GPU (4–5× faster tok/s).
        </div>
      )}

      {/* Sub-header inside chat */}
      <div className="flex items-center justify-between border-b border-[#EFECE4] bg-[#FAF8F4]/50 px-4 py-2 text-[11px] text-[#6B7280]">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 font-medium text-[#059669]">
            <span className="h-1.5 w-1.5 rounded-full bg-[#059669]" />
            {opfsFilesServed} OPFS files · 0 HF requests
          </span>
          {supportsVision && (
            <span className="rounded bg-[#EFF6FF] border border-[#2563EB]/20 px-1.5 py-0.5 text-[10px] font-semibold text-[#1D4ED8]">
              Vision + Audio Enabled
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {tokensPerSec > 0 && (
            <span className="font-mono font-semibold text-[#059669]">{tokensPerSec} tok/s</span>
          )}
          {messages.length > 0 && (
            <button
              type="button"
              onClick={onClearChat}
              disabled={isGenerating}
              className="rounded border border-[#E5E0D5] bg-white px-2 py-0.5 text-[10px] font-medium text-[#4B5563] hover:border-[#DC2626]/40 hover:text-[#DC2626] disabled:opacity-40 transition"
            >
              Clear Chat
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Messages Pane (fixed max-height container so outer page NEVER jumps!) */}
      <div className="relative flex-1 overflow-hidden">
        <div
          ref={scrollContainerRef}
          onScroll={handleScroll}
          className="h-full max-h-[540px] overflow-y-auto px-4 py-4 space-y-4"
        >
          {messages.length === 0 ? (
            <div className="flex h-full min-h-[280px] flex-col items-center justify-center text-center py-6">
              <div className="mb-2 rounded-full bg-[#ECFDF5] border border-[#059669]/25 px-3 py-1 text-xs font-semibold text-[#059669]">
                ✓ {modelName} is running 100% locally on your {device?.toUpperCase() || "GPU"}
              </div>
              <p className="max-w-md text-xs text-[#6B7280]">
                {supportsVision
                  ? "Send text, drop an image, attach audio, or upload code/text files — everything stays on your device."
                  : "Ask anything or attach a text/code file — inference runs completely offline on your browser GPU."}
              </p>
              <div className="mt-4 flex flex-wrap justify-center gap-2 max-w-lg">
                {starterPrompts.map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => handleSubmit(p)}
                    className="rounded-xl border border-[#E5E0D5] bg-[#FAF8F4] px-3 py-2 text-xs text-[#374151] hover:border-[#2563EB] hover:bg-[#EFF6FF]/60 hover:text-[#1D4ED8] transition text-left"
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m, i) => {
              const isUser = m.role === "user";
              const segments = parseMessageSegments(m.content || "");
              const isStreamingThis = isGenerating && i === messages.length - 1 && !isUser;

              return (
                <div
                  key={i}
                  className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}
                >
                  <div className="mb-1 flex items-center gap-2 px-1 text-[10px] font-semibold uppercase tracking-wider text-[#9CA3AF]">
                    <span>{isUser ? "You" : modelName}</span>
                  </div>

                  <div
                    className={`max-w-[90%] rounded-2xl px-4 py-3 text-sm leading-relaxed shadow-xs ${
                      isUser
                        ? "bg-[#14171F] text-white"
                        : "border border-[#E5E0D5] bg-[#FAF8F4] text-[#14171F]"
                    }`}
                  >
                    {/* User / Assistant Attachments */}
                    {m.attachments && m.attachments.length > 0 && (
                      <div className="mb-2.5 flex flex-wrap gap-2">
                        {m.attachments.map((att) => (
                          <div
                            key={att.id}
                            className={`overflow-hidden rounded-xl border ${
                              isUser
                                ? "border-white/15 bg-white/10"
                                : "border-[#E5E0D5] bg-white"
                            }`}
                          >
                            {att.kind === "image" && att.dataUrl ? (
                              <div className="relative group">
                                {/* eslint-disable-next-line @next/next/no-img-element */}
                                <img
                                  src={att.dataUrl}
                                  alt={att.name}
                                  className="max-h-44 max-w-[220px] object-cover"
                                />
                                <button
                                  type="button"
                                  onClick={() => downloadDataUrl(att.dataUrl!, att.name)}
                                  className="absolute right-1.5 bottom-1.5 rounded-md bg-black/75 px-2 py-0.5 text-[10px] font-semibold text-white opacity-0 group-hover:opacity-100 transition"
                                >
                                  Download ↓
                                </button>
                              </div>
                            ) : att.kind === "audio" && att.dataUrl ? (
                              <div className="p-2 flex flex-col gap-1">
                                <div className="flex items-center justify-between gap-2 text-[11px]">
                                  <span className="truncate max-w-[160px] font-medium">🎵 {att.name}</span>
                                  <button
                                    type="button"
                                    onClick={() => downloadDataUrl(att.dataUrl!, att.name)}
                                    className="text-[10px] underline"
                                  >
                                    Download
                                  </button>
                                </div>
                                <audio controls src={att.dataUrl} className="h-7 w-48" />
                              </div>
                            ) : (
                              <div className="px-2.5 py-1.5 text-[11px] flex items-center gap-1.5">
                                <span>📄 {att.name}</span>
                                <span className="opacity-65">({(att.size / 1024).toFixed(1)} KB)</span>
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Message Body (with code block + inline media rendering) */}
                    {m.content ? (
                      <div className="space-y-2.5 break-words">
                        {segments.map((seg, sIdx) => {
                          if (seg.type === "code") {
                            const cKey = `${i}-code-${sIdx}`;
                            const ext = seg.lang && seg.lang !== "txt" ? seg.lang : "txt";
                            return (
                              <div
                                key={sIdx}
                                className="overflow-hidden rounded-xl border border-[#1E293B] bg-[#0F172A] text-slate-100"
                              >
                                <div className="flex items-center justify-between border-b border-slate-800 bg-slate-900/90 px-3 py-1.5 text-[10px] font-mono text-slate-400">
                                  <span>{seg.lang || "code"}</span>
                                  <div className="flex items-center gap-2">
                                    <button
                                      type="button"
                                      onClick={() => handleCopy(cKey, seg.value)}
                                      className="hover:text-white transition"
                                    >
                                      {copiedKey === cKey ? "Copied ✓" : "Copy"}
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() =>
                                        downloadBlob(
                                          new Blob([seg.value], { type: "text/plain;charset=utf-8" }),
                                          `snippet-${i + 1}.${ext}`
                                        )
                                      }
                                      className="hover:text-emerald-300 transition"
                                    >
                                      Download ↓
                                    </button>
                                  </div>
                                </div>
                                <pre className="overflow-x-auto p-3 text-xs font-mono leading-relaxed">
                                  <code>{seg.value}</code>
                                </pre>
                              </div>
                            );
                          }
                          if (seg.type === "data-image") {
                            return (
                              <div key={sIdx} className="inline-block overflow-hidden rounded-xl border border-[#E5E0D5] bg-white p-1.5">
                                {/* eslint-disable-next-line @next/next/no-img-element */}
                                <img src={seg.src} alt="Generated media" className="max-h-64 rounded-lg" />
                                <button
                                  type="button"
                                  onClick={() => downloadDataUrl(seg.src, `generated-${i + 1}.png`)}
                                  className="mt-1.5 w-full rounded-lg bg-[#14171F] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#2563EB] transition"
                                >
                                  Download Media ↓
                                </button>
                              </div>
                            );
                          }
                          return (
                            <div key={sIdx} className="whitespace-pre-wrap">
                              {seg.value}
                            </div>
                          );
                        })}
                      </div>
                    ) : isStreamingThis ? (
                      <span className="inline-flex items-center gap-1 text-xs text-[#6B7280]">
                        Thinking locally on WebGPU…
                      </span>
                    ) : null}
                  </div>

                  {/* Assistant Action Bar (Copy & Download Response) */}
                  {!isUser && m.content && !isStreamingThis && (
                    <div className="mt-1 flex items-center gap-2 px-1 text-[11px] text-[#6B7280]">
                      <button
                        type="button"
                        onClick={() => handleCopy(`msg-${i}`, m.content)}
                        className="hover:text-[#14171F] transition"
                      >
                        {copiedKey === `msg-${i}` ? "Copied ✓" : "Copy"}
                      </button>
                      <span>·</span>
                      <button
                        type="button"
                        onClick={() =>
                          downloadBlob(
                            new Blob([m.content], { type: "text/markdown;charset=utf-8" }),
                            `${modelName.toLowerCase().replace(/[^a-z0-9]+/g, "-")}-reply-${i + 1}.md`
                          )
                        }
                        className="hover:text-[#2563EB] transition"
                      >
                        Download .md ↓
                      </button>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        {/* Floating Jump-to-Bottom Button when user scrolled up */}
        {userScrolledUp && (
          <button
            type="button"
            onClick={jumpToBottom}
            className="absolute bottom-3 right-4 rounded-full border border-[#E5E0D5] bg-white/95 px-3 py-1.5 text-[11px] font-semibold text-[#14171F] shadow-md hover:border-[#2563EB] hover:text-[#2563EB] transition"
          >
            ↓ Latest messages
          </button>
        )}
      </div>

      {/* Upgraded Multimodal Prompt Composer */}
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          if (e.dataTransfer.files?.length) {
            void addFiles(e.dataTransfer.files);
          }
        }}
        className="border-t border-[#E5E0D5] bg-[#FAF8F4]/80 p-3"
      >
        {attachErr && (
          <div className="mb-2 flex items-center justify-between rounded-lg border border-[#FCA5A5] bg-[#FEF2F2] px-2.5 py-1 text-[11px] text-[#B91C1C]">
            <span>{attachErr}</span>
            <button type="button" onClick={() => setAttachErr(null)} className="font-bold">
              ×
            </button>
          </div>
        )}

        {/* Pending Attachment Chips */}
        {attachments.length > 0 && (
          <div className="mb-2 flex flex-wrap gap-2">
            {attachments.map((att) => (
              <div
                key={att.id}
                className="flex items-center gap-2 rounded-xl border border-[#E5E0D5] bg-white p-1.5 pr-2 text-xs shadow-2xs"
              >
                {att.kind === "image" && att.dataUrl ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={att.dataUrl} alt={att.name} className="h-8 w-8 rounded-lg object-cover" />
                ) : (
                  <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#FAF8F4] text-sm">
                    {att.kind === "audio" ? "🎵" : "📄"}
                  </span>
                )}
                <div className="max-w-[140px]">
                  <div className="truncate font-medium text-[#14171F] text-[11px]">{att.name}</div>
                  <div className="text-[10px] text-[#6B7280]">{(att.size / 1024).toFixed(1)} KB</div>
                </div>
                <button
                  type="button"
                  onClick={() => setAttachments((prev) => prev.filter((x) => x.id !== att.id))}
                  className="ml-1 rounded-full px-1.5 py-0.5 text-xs font-bold text-[#6B7280] hover:bg-[#FEF2F2] hover:text-[#DC2626]"
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}

        {/* Hidden file inputs */}
        <input
          ref={imageInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            if (e.target.files?.length) void addFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <input
          ref={audioInputRef}
          type="file"
          accept="audio/*"
          className="hidden"
          onChange={(e) => {
            if (e.target.files?.length) void addFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <input
          ref={fileInputRef}
          type="file"
          accept=".txt,.md,.json,.csv,.py,.ts,.tsx,.js,.jsx,.html,.css,.sql,.yaml,.yml,.xml"
          className="hidden"
          onChange={(e) => {
            if (e.target.files?.length) void addFiles(e.target.files);
            e.target.value = "";
          }}
        />

        <div className="rounded-2xl border border-[#D8D2C5] bg-white p-2 shadow-2xs focus-within:border-[#2563EB] focus-within:ring-2 focus-within:ring-[#2563EB]/15 transition">
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              e.target.style.height = "auto";
              e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`;
            }}
            onPaste={(e) => {
              const items = e.clipboardData?.files;
              if (items && items.length > 0) {
                void addFiles(items);
              }
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            placeholder={
              supportsVision
                ? `Message ${modelName} or drop an image / audio / file... (Enter to send)`
                : `Message ${modelName} or attach a text/code file... (Enter to send)`
            }
            disabled={isGenerating}
            className="w-full resize-none bg-transparent px-2 py-1.5 text-sm text-[#14171F] placeholder:text-[#9CA3AF] outline-none max-h-[140px]"
          />

          <div className="mt-1.5 flex items-center justify-between gap-2 border-t border-[#F3F0E8] pt-1.5">
            <div className="flex flex-wrap items-center gap-1">
              {supportsVision && (
                <button
                  type="button"
                  disabled={isGenerating}
                  onClick={() => imageInputRef.current?.click()}
                  title="Attach image (Vision)"
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E0D5] bg-[#FAF8F4] px-2 py-1 text-[11px] font-medium text-[#374151] hover:border-[#2563EB]/50 hover:text-[#2563EB] disabled:opacity-40 transition"
                >
                  <span>🖼️</span>
                  <span>Image</span>
                </button>
              )}
              {supportsAudio && (
                <button
                  type="button"
                  disabled={isGenerating}
                  onClick={() => audioInputRef.current?.click()}
                  title="Attach audio clip (WAV/MP3)"
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E0D5] bg-[#FAF8F4] px-2 py-1 text-[11px] font-medium text-[#374151] hover:border-[#7C3AED]/50 hover:text-[#7C3AED] disabled:opacity-40 transition"
                >
                  <span>🎙️</span>
                  <span>Audio</span>
                </button>
              )}
              <button
                type="button"
                disabled={isGenerating}
                onClick={() => fileInputRef.current?.click()}
                title="Attach text or code file"
                className="inline-flex items-center gap-1 rounded-lg border border-[#E5E0D5] bg-[#FAF8F4] px-2 py-1 text-[11px] font-medium text-[#374151] hover:border-[#059669]/50 hover:text-[#059669] disabled:opacity-40 transition"
              >
                <span>📎</span>
                <span>File</span>
              </button>
            </div>

            {isGenerating ? (
              <button
                type="button"
                onClick={onStop}
                className="rounded-xl bg-[#DC2626] px-3.5 py-1.5 text-xs font-bold text-white hover:bg-[#B91C1C] transition"
              >
                ■ Stop
              </button>
            ) : (
              <button
                type="button"
                disabled={!input.trim() && attachments.length === 0}
                onClick={() => handleSubmit()}
                className="rounded-xl bg-[#2563EB] px-4 py-1.5 text-xs font-bold text-white hover:bg-[#1D4ED8] disabled:opacity-40 transition"
              >
                Send ↑
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
