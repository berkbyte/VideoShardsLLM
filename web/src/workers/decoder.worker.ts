/// <reference lib="webworker" />

import * as MP4Box from "mp4box";
import {
  isShardCachedAndValid,
  openStreamingShardWriter,
  saveManifestToOpfs,
  writeVerifiedShard,
} from "../lib/opfs";
import { FrameDecoder, sha256Hex } from "../lib/protocol";
import {
  V2_BITS_PER_FRAME,
  V2_INTERLEAVE_STRIDE,
  V2_LDPC_K_BYTES,
  V2_LDPC_N,
  V2_N_LDPC_PER_SB,
  V2_N_RS_PER_SB,
  V2_RS_K,
  V2_RS_NSIZE,
  V2_RS_NSYM,
  V2_SB_CAP_BYTES,
  V2_SB_FRAMES,
  V2_SB_INFO_BYTES,
  V2_SB_RAW_BITS,
  V2_WARMUP_FRAMES,
  V2QcLdpcDecoder,
  extractV2FrameLlrsFromYPlane,
  rsDecodeWithErasures,
  vs2zDecompressBlockTimed,
} from "../lib/v2-protocol";
import { WebGpuFrameExtractor } from "../lib/webgpu-decoder";
import { WebGpuV2Decoder } from "../lib/webgpu-v2-decoder";
import type {
  DecoderWorkerOutMessage,
  ManifestShardEntry,
  PerfExperiments,
  PerfSbRecord,
  XManifest,
} from "../lib/types";

declare const self: DedicatedWorkerGlobalScope;

function nowEpochMs(): number {
  return performance.timeOrigin + performance.now();
}

const workerWindowState = {
  visibilityState: "visible",
  hasFocus: true,
  lastChangeTs: 0,
};

function post(msg: DecoderWorkerOutMessage): void {
  self.postMessage(msg);
}

/**
 * Extract raw avcC / hvcC box bytes from an MP4Box track for WebCodecs VideoDecoderConfig.description
 */
function extractAvcDescription(
  mp4boxFile: MP4Box.ISOFile,
  trackId: number
): Uint8Array | undefined {
  const trak = mp4boxFile.getTrackById(trackId);
  if (!trak) return undefined;
  const entries = trak.mdia?.minf?.stbl?.stsd?.entries;
  if (!entries || entries.length === 0) return undefined;

  for (const entry of entries) {
    const box = entry.avcC || entry.hvcC || entry.vpcC || entry.av1C;
    if (box) {
      const stream = new MP4Box.DataStream(undefined, 0, MP4Box.DataStream.BIG_ENDIAN);
      box.write(stream);
      // Skip the 8-byte ISO BMFF box header (size + type)
      return new Uint8Array(stream.buffer, 8);
    }
  }
  return undefined;
}

async function decodeShardMp4(
  shard: ManifestShardEntry,
  shardIndex: number,
  totalShards: number,
  blockSize: number,
  rsNsym: number,
  verifiedSoFar: number,
  cachedSoFar: number
): Promise<{ data: Uint8Array; sha256: string; rsCorrectedBytes: number }> {
  post({
    type: "progress",
    shardIndex,
    totalShards,
    shardId: shard.id,
    status: "fetching",
    framesDecoded: 0,
    totalFrames: shard.frames,
    fps: 0,
    rsCorrectedBytes: 0,
    verifiedShards: verifiedSoFar,
    cachedShards: cachedSoFar,
  });

  const resp = await fetch(shard.url, { mode: "cors", referrerPolicy: "no-referrer" });
  if (!resp.ok) {
    throw new Error(`Failed to fetch shard ${shard.id} (${shard.url}): HTTP ${resp.status}`);
  }
  const mp4ArrayBuffer = await resp.arrayBuffer();

  const frameDecoder = new FrameDecoder(blockSize, rsNsym);
  let gpuExtractor = await WebGpuFrameExtractor.create(blockSize, rsNsym);
  let decodeBackend: "webgpu" | "cpu" = gpuExtractor ? "webgpu" : "cpu";
  const decodedFrames = new Map<number, Uint8Array>();
  let expectedFrames = shard.frames;
  let totalRsCorrected = 0;
  let framesProcessed = 0;
  const decodeStartMs = performance.now();
  let lastProgressMs = 0;

  let videoDecoder: VideoDecoder | null = null;
  let decodeError: Error | null = null;
  let reusableFrameBuf = new Uint8Array(0);

  // Queue pending VideoFrame copyTo operations sequentially so decode() never races
  let frameQueue: Promise<void> = Promise.resolve();
  let pendingFrames = 0;

  let pendingResolve: (() => void) | null = null;
  const notifyFrameDone = () => {
    if (pendingResolve) {
      const r = pendingResolve;
      pendingResolve = null;
      r();
    }
  };

  const handleVideoFrame = (frame: VideoFrame) => {
    pendingFrames++;
    const work = async () => {
      try {
        let res;
        if (gpuExtractor) {
          try {
            const packed = await gpuExtractor.extractFrameBytes(frame);
            res = frameDecoder.decodePackedFrameBytes(packed);
          } catch {
            // Graceful fallback to CPU plane-0 copyTo if external texture import fails
            gpuExtractor.destroy();
            gpuExtractor = null;
            decodeBackend = "cpu";
          }
        }

        if (!res) {
          const format = frame.format;
          const allocSize = frame.allocationSize();
          if (reusableFrameBuf.byteLength < allocSize) {
            reusableFrameBuf = new Uint8Array(allocSize);
          }
          const target = reusableFrameBuf.subarray(0, allocSize);
          const layout = await frame.copyTo(target);
          const plane0 = layout[0];
          const yPlane = target.subarray(plane0.offset);
          const stride = plane0.stride;

          if (
            format &&
            !format.startsWith("I420") &&
            !format.startsWith("NV12") &&
            !format.startsWith("I422") &&
            !format.startsWith("I444")
          ) {
            throw new Error(`Unexpected VideoFrame pixel format: ${format}`);
          }
          res = frameDecoder.decodeLumaPlane(yPlane, stride);
        }

        framesProcessed++;
        totalRsCorrected += res.rsCorrectedBytes;

        if (res.header && res.payload) {
          expectedFrames = res.header.totalFrames;
          if (!decodedFrames.has(res.header.frameIndex)) {
            decodedFrames.set(res.header.frameIndex, res.payload);
          }
        }

        const now = performance.now();
        if (now - lastProgressMs >= 100 || decodedFrames.size === expectedFrames) {
          lastProgressMs = now;
          const elapsedSec = Math.max(0.001, (now - decodeStartMs) / 1000);
          post({
            type: "progress",
            shardIndex,
            totalShards,
            shardId: shard.id,
            status: "decoding",
            framesDecoded: decodedFrames.size,
            totalFrames: expectedFrames,
            fps: Math.round((framesProcessed / elapsedSec) * 10) / 10,
            rsCorrectedBytes: totalRsCorrected,
            verifiedShards: verifiedSoFar,
            cachedShards: cachedSoFar,
            decodeBackend,
          });
        }
      } catch (err) {
        if (!decodeError) {
          decodeError = err instanceof Error ? err : new Error(String(err));
        }
      } finally {
        frame.close();
        pendingFrames--;
        notifyFrameDone();
      }
    };
    frameQueue = frameQueue.then(work);
  };

  // Demux all samples first via MP4Box into EncodedVideoChunks, then feed VideoDecoder with backpressure
  const { config, chunks } = await new Promise<{
    config: VideoDecoderConfig;
    chunks: EncodedVideoChunk[];
  }>((resolve, reject) => {
    const mp4boxFile = MP4Box.createFile();
    let videoTrackId: number | null = null;
    let totalSamplesExpected = 0;
    let decoderConfig: VideoDecoderConfig | null = null;
    const collected: EncodedVideoChunk[] = [];

    mp4boxFile.onError = (err: string) => {
      reject(new Error(`MP4Box demux error: ${err}`));
    };

    mp4boxFile.onReady = (info: MP4Box.Movie) => {
      const videoTrack = info.videoTracks[0];
      if (!videoTrack) {
        reject(new Error("No video track found in shard MP4"));
        return;
      }
      videoTrackId = videoTrack.id;
      totalSamplesExpected = videoTrack.nb_samples;
      const description = extractAvcDescription(mp4boxFile, videoTrack.id);

      decoderConfig = {
        codec: videoTrack.codec.startsWith("vp08") ? "vp8" : videoTrack.codec,
        codedWidth: videoTrack.track_width || 1920,
        codedHeight: videoTrack.track_height || 1080,
        hardwareAcceleration: "prefer-hardware",
        ...(description ? { description } : {}),
      };

      mp4boxFile.setExtractionOptions(videoTrack.id, null, { nbSamples: 256 });
      mp4boxFile.start();
    };

    mp4boxFile.onSamples = (
      _trackId: number,
      _user: unknown,
      batch: MP4Box.Sample[]
    ) => {
      for (const sample of batch) {
        if (!sample.data) continue;
        collected.push(
          new EncodedVideoChunk({
            type: sample.is_sync ? "key" : "delta",
            timestamp: Math.round((1_000_000 * sample.cts) / sample.timescale),
            duration: Math.round((1_000_000 * sample.duration) / sample.timescale),
            data: sample.data,
          })
        );
      }
      if (videoTrackId !== null) {
        mp4boxFile.releaseUsedSamples(videoTrackId, collected.length);
      }
      if (collected.length >= totalSamplesExpected && decoderConfig) {
        resolve({ config: decoderConfig, chunks: collected });
      }
    };

    const buf = mp4ArrayBuffer as MP4Box.MP4BoxBuffer;
    buf.fileStart = 0;
    mp4boxFile.appendBuffer(buf);
    mp4boxFile.flush();

    if (totalSamplesExpected === 0) {
      reject(new Error("MP4 contained 0 video samples"));
    }
  });

  videoDecoder = new VideoDecoder({
    output: handleVideoFrame,
    error: (e) => {
      decodeError = e instanceof Error ? e : new Error(String(e));
    },
  });
  videoDecoder.configure(config);

  for (const chunk of chunks) {
    if (decodeError) break;
    while (videoDecoder.decodeQueueSize > 24 || pendingFrames > 16) {
      await new Promise<void>((resolve) => {
        pendingResolve = resolve;
        videoDecoder!.addEventListener("dequeue", () => resolve(), { once: true });
      });
      if (decodeError) break;
    }
    if (decodeError) break;
    videoDecoder.decode(chunk);
  }

  await videoDecoder.flush();
  videoDecoder.close();
  await frameQueue;
  if (gpuExtractor) {
    (gpuExtractor as WebGpuFrameExtractor).destroy();
    gpuExtractor = null;
  }

  if (decodeError) {
    throw decodeError;
  }

  post({
    type: "progress",
    shardIndex,
    totalShards,
    shardId: shard.id,
    status: "verifying",
    framesDecoded: decodedFrames.size,
    totalFrames: expectedFrames,
    fps: Math.round(
      (framesProcessed / Math.max(0.001, (performance.now() - decodeStartMs) / 1000)) * 10
    ) / 10,
    rsCorrectedBytes: totalRsCorrected,
    verifiedShards: verifiedSoFar,
    cachedShards: cachedSoFar,
  });

  // Verify no missing frames
  const missing: number[] = [];
  for (let i = 0; i < expectedFrames; i++) {
    if (!decodedFrames.has(i)) missing.push(i);
  }
  if (missing.length > 0) {
    throw new Error(
      `Shard ${shard.id}: missing ${missing.length}/${expectedFrames} frames (first: ${missing.slice(0, 5).join(", ")})`
    );
  }

  // Reassemble shard bytes
  let totalSize = 0;
  for (let i = 0; i < expectedFrames; i++) {
    totalSize += decodedFrames.get(i)!.byteLength;
  }
  const assembled = new Uint8Array(totalSize);
  let offset = 0;
  for (let i = 0; i < expectedFrames; i++) {
    const part = decodedFrames.get(i)!;
    assembled.set(part, offset);
    offset += part.byteLength;
  }

  const actualSha256 = await sha256Hex(assembled);
  if (actualSha256 !== shard.sha256) {
    throw new Error(
      `Shard ${shard.id} SHA-256 mismatch! expected=${shard.sha256} actual=${actualSha256}`
    );
  }

  return {
    data: assembled,
    sha256: actualSha256,
    rsCorrectedBytes: totalRsCorrected,
  };
}

/**
 * Decode a VideoShardsLLM v2-4K Zırhlı MP4 (3840x2160 @ 6fps, 4x4 Gray PAM-8,
 * Z=64 QC-IRA-LDPC + Syndrome-Erasure RS + streaming VS2Z deflate) directly into OPFS.
 */
async function decodeV2ShardToOpfs(
  manifest: XManifest,
  manifestKey: string,
  shard: ManifestShardEntry,
  shardIndex: number,
  totalShards: number,
  verifiedSoFar: number,
  cachedSoFar: number,
  v2WorkerIndex = 0,
  v2WorkerCount = 1,
  v2SinkPort?: MessagePort,
  v2SourcePorts?: MessagePort[],
  perfEnabled = false,
  runId = "",
  experiments: PerfExperiments = {
    videoMode: "auto",
    uiMode: "normal",
    optimizeForLatency: true,
  }
): Promise<{ rsCorrectedBytes: number }> {
  const isCoordinator = v2WorkerIndex === 0;
  post({
    type: "progress",
    shardIndex,
    totalShards,
    shardId: shard.id,
    status: "fetching",
    framesDecoded: 0,
    totalFrames: shard.frames,
    fps: 0,
    rsCorrectedBytes: 0,
    verifiedShards: verifiedSoFar,
    cachedShards: cachedSoFar,
  });

  const warmupFrames = manifest.codec.warmup ?? V2_WARMUP_FRAMES;
  const sbFrames = manifest.codec.sb_frames ?? V2_SB_FRAMES;
  const ldpcNb = manifest.codec.ldpc_nb ?? 128;
  const ldpcKb = manifest.codec.ldpc_kb ?? 88;
  const ldpcZ = manifest.codec.ldpc_z ?? 64;
  const rsNsym = manifest.codec.rs ?? V2_RS_NSYM;
  const stride = manifest.codec.stride ?? V2_INTERLEAVE_STRIDE;

  const gpuV2 = await WebGpuV2Decoder.create(ldpcNb, ldpcKb, ldpcZ, 3);
  const qc = gpuV2 ? null : new V2QcLdpcDecoder(ldpcNb, ldpcKb, ldpcZ, 3);
  const kBytes = (ldpcKb * ldpcZ) >>> 3;
  const sbLlrs = gpuV2 ? null : new Float32Array(V2_SB_RAW_BITS);
  const cwLlr = gpuV2 ? null : new Float32Array(V2_LDPC_N);
  const infoBytes = new Uint8Array(V2_SB_INFO_BYTES);
  const ldpcFailed = new Uint8Array(V2_N_LDPC_PER_SB);
  const rsHasErr = new Uint8Array(V2_N_RS_PER_SB);
  const rsCw = new Uint8Array(V2_RS_NSIZE);

  const vs2zExpected = manifest.vs2z_bytes ?? shard.size;
  const totalSbsExpected = shard.superblocks ?? Math.ceil(vs2zExpected / V2_SB_CAP_BYTES);

  // Offload VS2Z inflate + unshuffle + OPFS sync writes to a dedicated writer worker
  // with a bounded 4-SB queue so CPU inflate (~55ms/SB) and Windows NTFS flushes never stall VideoDecoder/WebGPU!
  let writerWorker: Worker | null = null;
  let writer: Awaited<ReturnType<typeof openStreamingShardWriter>> | null = null;
  let writerInflight = 0;
  const MAX_WRITER_INFLIGHT = 4;
  let writerSlotResolve: (() => void) | null = null;
  let writerFinishedResolve: (() => void) | null = null;
  let writerFinishedReject: ((err: Error) => void) | null = null;
  let latestBytesWritten = 0;

  interface PendingWriterMeta {
    sbIdx: number;
    netMs: number;
    vidMs: number;
    ldpcMs: number;
    rsCpuMs: number;
    rsRepairedCount: number;
    vidModeLabel: "HW" | "SW";
    writerQueueDepth: number;
    inStats?: SbInputStats;
  }
  const pendingWriterMeta = new Map<number, PendingWriterMeta>();

  if (isCoordinator && typeof Worker !== "undefined") {
    try {
      const ww = new Worker(
        new URL("./opfs-writer.worker.ts", import.meta.url),
        { type: "module" }
      );
      await new Promise<void>((resolve, reject) => {
        const onInitMsg = (ev: MessageEvent) => {
          if (ev.data?.type === "ready") {
            ww.removeEventListener("message", onInitMsg);
            resolve();
          } else if (ev.data?.type === "error") {
            ww.removeEventListener("message", onInitMsg);
            reject(new Error(ev.data.message || "OPFS writer worker init failed"));
          }
        };
        ww.addEventListener("message", onInitMsg);
        ww.onerror = (e) => reject(new Error(e.message || "OPFS writer worker failed"));
        ww.postMessage({
          type: "init",
          manifestKey,
          shardId: shard.id,
          vs2zExpected,
        });
      });
      writerWorker = ww;
    } catch {
      writerWorker = null;
    }
  }
  if (isCoordinator && !writerWorker) {
    writer = await openStreamingShardWriter(manifestKey, shard.id);
  }
  let vs2zReceived = 0;
  let vs2zBuf = new Uint8Array(0);
  let vs2zHeaderParsed = false;
  let vs2zBlocksLeft = 0;

  let framesSeen = 0;
  let sbLocalFrame = 0;
  let currentSbIdx = 0;
  let totalRsCorrected = 0;
  let reusableFrameBuf = new Uint8Array(0);
  const decodeStartMs = performance.now();
  let lastProgressMs = 0;

  let videoDecoder: VideoDecoder | null = null;
  let decodeError: Error | null = null;
  let frameQueue: Promise<void> = Promise.resolve();
  let pendingFrames = 0;
  let pendingResolve: (() => void) | null = null;
  const notifyFrameDone = () => {
    if (pendingResolve) {
      const r = pendingResolve;
      pendingResolve = null;
      r();
    }
  };

  const lastVs2zTiming = {
    inflateMs: 0,
    unshuffleMs: 0,
    copyMs: 0,
    opfsWriteMs: 0,
  };

  const feedVs2zBytes = async (chunk: Uint8Array) => {
    if (!writer) return;
    const tCopy0 = performance.now();
    const merged = new Uint8Array(vs2zBuf.byteLength + chunk.byteLength);
    merged.set(vs2zBuf, 0);
    merged.set(chunk, vs2zBuf.byteLength);
    vs2zBuf = merged;
    let copyMs = performance.now() - tCopy0;
    let inflateMs = 0;
    let unshuffleMs = 0;
    let opfsWriteMs = 0;

    let pos = 0;
    if (!vs2zHeaderParsed) {
      if (vs2zBuf.byteLength < 20) {
        lastVs2zTiming.inflateMs = 0;
        lastVs2zTiming.unshuffleMs = 0;
        lastVs2zTiming.copyMs = copyMs;
        lastVs2zTiming.opfsWriteMs = 0;
        return;
      }
      const dv = new DataView(vs2zBuf.buffer, vs2zBuf.byteOffset, 20);
      if (
        vs2zBuf[0] !== 0x56 ||
        vs2zBuf[1] !== 0x53 ||
        vs2zBuf[2] !== 0x32 ||
        vs2zBuf[3] !== 0x5a
      ) {
        throw new Error("Invalid VS2Z magic header in decoded v2 stream");
      }
      vs2zBlocksLeft = dv.getUint32(8, true);
      vs2zHeaderParsed = true;
      pos = 20;
    }

    const rawBlocks: Uint8Array[] = [];
    while (vs2zBlocksLeft > 0 && vs2zBuf.byteLength - pos >= 9) {
      const dv = new DataView(vs2zBuf.buffer, vs2zBuf.byteOffset + pos, 9);
      const xformId = dv.getUint8(0);
      const rawLen = dv.getUint32(1, true);
      const compLen = dv.getUint32(5, true);
      if (vs2zBuf.byteLength - pos < 9 + compLen) break;
      const compSlice = vs2zBuf.subarray(pos + 9, pos + 9 + compLen);
      const res = vs2zDecompressBlockTimed(xformId, rawLen, compSlice);
      inflateMs += res.inflateMs;
      unshuffleMs += res.unshuffleMs;
      rawBlocks.push(res.data);
      pos += 9 + compLen;
      vs2zBlocksLeft--;
    }
    if (rawBlocks.length > 0) {
      const tMerge0 = performance.now();
      let totalRaw = 0;
      for (const b of rawBlocks) totalRaw += b.byteLength;
      const mergedRaw = new Uint8Array(totalRaw);
      let off = 0;
      for (const b of rawBlocks) {
        mergedRaw.set(b, off);
        off += b.byteLength;
      }
      copyMs += performance.now() - tMerge0;

      const tW0 = performance.now();
      await writer.writeChunk(mergedRaw);
      opfsWriteMs += performance.now() - tW0;
    }

    if (pos > 0) {
      const tTail0 = performance.now();
      vs2zBuf = vs2zBuf.slice(pos);
      copyMs += performance.now() - tTail0;
    }

    lastVs2zTiming.inflateMs = inflateMs;
    lastVs2zTiming.unshuffleMs = unshuffleMs;
    lastVs2zTiming.copyMs = copyMs;
    lastVs2zTiming.opfsWriteMs = opfsWriteMs;
  };

  // Ordered Super-Block collector on Coordinator (Worker 0)
  const pendingSbs = new Map<number, Uint8Array>();
  let nextSbToWrite = 0;
  let writeChain: Promise<void> = Promise.resolve();
  let allSbsDoneResolve: (() => void) | null = null;

  const enqueueDecodedSb = (sbIdx: number, data: Uint8Array) => {
    pendingSbs.set(sbIdx, data);
    writeChain = writeChain.then(async () => {
      try {
        while (pendingSbs.has(nextSbToWrite)) {
          const buf = pendingSbs.get(nextSbToWrite)!;
          pendingSbs.delete(nextSbToWrite);
          const take = Math.min(V2_SB_CAP_BYTES, vs2zExpected - vs2zReceived);
          if (take > 0) {
            await feedVs2zBytes(buf.subarray(0, take));
            vs2zReceived += take;
          }
          nextSbToWrite++;
        }
        if (nextSbToWrite >= totalSbsExpected && allSbsDoneResolve) {
          allSbsDoneResolve();
          allSbsDoneResolve = null;
        }
      } catch (err) {
        if (!decodeError) {
          decodeError = err instanceof Error ? err : new Error(String(err));
        }
        if (allSbsDoneResolve) {
          allSbsDoneResolve();
          allSbsDoneResolve = null;
        }
      }
    });
  };

  if (isCoordinator && v2SourcePorts && v2SourcePorts.length > 0) {
    for (const port of v2SourcePorts) {
      port.onmessage = (ev: MessageEvent<{ type: string; sbIdx: number; buffer: ArrayBuffer }>) => {
        if (ev.data?.type === "v2_sb_data") {
          enqueueDecodedSb(ev.data.sbIdx, new Uint8Array(ev.data.buffer));
        }
      };
      port.start();
    }
  }

  let lastTimingNote = "";
  let lastLdpcMs = 0;
  let completedFrames = 0;
  let lastCompletedDoneAt = 0;
  const completedSbIntervals: number[] = [];

  interface SbInputStats {
    startAt: number;
    visAtStart: string;
    focusAtStart: boolean;
    requestedVideoMode: "hw" | "sw";
    fetchTotalMs: number;
    netWaitMs: number;
    fetchRetries: number;
    fetchTimeouts: number;
    fetchBytes: number;
    demuxMs: number;
    frameWaitMs: number;
    maxDecodeQueue: number;
    maxReadyFrames: number;
    ingestCpuMs: number;
    gpuWaitMs: number;
    vidWallMs: number;
    modeSwitchReason?: string;
  }

  const finalizeCompletedSb = (
    sbIdxForBlock: number,
    doneAt: number,
    bytesWritten: number,
    meta: PendingWriterMeta,
    vs2zTimings: { inflateMs: number; unshuffleMs: number; copyMs: number; opfsWriteMs: number },
    forceUi = false
  ): { doneAt: number; cardFps: number; perfRecord?: PerfSbRecord } => {
    completedFrames += sbFrames;
    latestBytesWritten = bytesWritten;

    if (lastCompletedDoneAt > 0) {
      completedSbIntervals.push(Math.max(1, doneAt - lastCompletedDoneAt));
      if (completedSbIntervals.length > 8) completedSbIntervals.shift();
    }
    lastCompletedDoneAt = doneAt;
    const windowMs = completedSbIntervals.reduce((a, b) => a + b, 0);
    const cardFps =
      completedSbIntervals.length > 0
        ? Math.round(((completedSbIntervals.length * sbFrames) / Math.max(0.001, windowMs / 1000)) * 10) / 10
        : 0;

    const vs2zTotalMs =
      vs2zTimings.inflateMs + vs2zTimings.unshuffleMs + vs2zTimings.copyMs + vs2zTimings.opfsWriteMs;
    lastTimingNote = `SB#${sbIdxForBlock} [${meta.vidModeLabel}]: net ${Math.round(meta.netMs)}ms · vid ${Math.round(meta.vidMs)}ms · ldpc ${Math.round(meta.ldpcMs)}ms · rs ${Math.round(meta.rsCpuMs)}ms (${meta.rsRepairedCount}) · vs2z ${Math.round(vs2zTotalMs)}ms`;

    const perfRecord: PerfSbRecord | undefined =
      perfEnabled && meta.inStats
        ? {
            runId,
            sbIdx: sbIdxForBlock,
            startAt: meta.inStats.startAt,
            doneAt,
            sbFrames,
            completedFrames,
            bytesWritten,
            writerQueueDepth: meta.writerQueueDepth,
            adapter: gpuV2?.adapterLabel || "CPU",
            requestedVideoMode: meta.inStats.requestedVideoMode,
            experiments,
            error: null,
            fetchTotalMs: Math.round(meta.inStats.fetchTotalMs * 10) / 10,
            netWaitMs: Math.round(meta.inStats.netWaitMs * 10) / 10,
            fetchRetries: meta.inStats.fetchRetries,
            fetchTimeouts: meta.inStats.fetchTimeouts,
            fetchBytes: meta.inStats.fetchBytes,
            demuxMs: Math.round(meta.inStats.demuxMs * 10) / 10,
            frameWaitMs: Math.round(meta.inStats.frameWaitMs * 10) / 10,
            maxDecodeQueue: meta.inStats.maxDecodeQueue,
            maxReadyFrames: meta.inStats.maxReadyFrames,
            ingestCpuMs: Math.round(meta.inStats.ingestCpuMs * 10) / 10,
            gpuWaitMs: Math.round(meta.inStats.gpuWaitMs * 10) / 10,
            ldpcReadbackMs: Math.round(meta.ldpcMs * 10) / 10,
            rsCpuMs: Math.round(meta.rsCpuMs * 10) / 10,
            rsRepairedCount: meta.rsRepairedCount,
            inflateMs: Math.round(vs2zTimings.inflateMs * 10) / 10,
            unshuffleMs: Math.round(vs2zTimings.unshuffleMs * 10) / 10,
            copyMs: Math.round(vs2zTimings.copyMs * 10) / 10,
            opfsWriteMs: Math.round(vs2zTimings.opfsWriteMs * 10) / 10,
            visAtStart: meta.inStats.visAtStart,
            focusAtStart: meta.inStats.focusAtStart,
            visAtDone: workerWindowState.visibilityState,
            focusAtDone: workerWindowState.hasFocus,
            crossedStateChange:
              workerWindowState.lastChangeTs >= meta.inStats.startAt &&
              workerWindowState.lastChangeTs <= doneAt,
            cardFpsReported: cardFps,
            ...(meta.inStats.modeSwitchReason ? { modeSwitchReason: meta.inStats.modeSwitchReason } : {}),
          }
        : undefined;

    const now = performance.now();
    const shouldEmitUi = forceUi || now - lastProgressMs > 750;
    if (shouldEmitUi || perfRecord) {
      if (shouldEmitUi) lastProgressMs = now;
      post({
        type: "progress",
        shardIndex,
        totalShards,
        shardId: shard.id,
        status: "decoding",
        framesDecoded: completedFrames,
        completedFrames,
        bytesWritten,
        totalFrames: shard.frames,
        fps: cardFps,
        rsCorrectedBytes: totalRsCorrected,
        verifiedShards: verifiedSoFar,
        cachedShards: cachedSoFar,
        decodeBackend: gpuV2 ? "webgpu" : "cpu",
        decodeGpuLabel: gpuV2?.adapterLabel || undefined,
        timingNote: lastTimingNote || undefined,
        ...(perfRecord ? { perfRecord } : {}),
      });
    }

    return { doneAt, cardFps, perfRecord };
  };

  if (writerWorker) {
    writerWorker.onmessage = (ev: MessageEvent) => {
      const m = ev.data;
      if (m?.type === "sb_done") {
        writerInflight = Math.max(0, writerInflight - 1);
        if (writerSlotResolve && writerInflight < MAX_WRITER_INFLIGHT) {
          const r = writerSlotResolve;
          writerSlotResolve = null;
          r();
        }
        const meta = pendingWriterMeta.get(m.sbIdx);
        if (meta) {
          pendingWriterMeta.delete(m.sbIdx);
          finalizeCompletedSb(
            m.sbIdx,
            m.doneAt,
            m.bytesWritten,
            meta,
            {
              inflateMs: m.inflateMs,
              unshuffleMs: m.unshuffleMs,
              copyMs: m.copyMs,
              opfsWriteMs: m.opfsWriteMs,
            },
            m.sbIdx + 1 === totalSbsExpected
          );
        }
      } else if (m?.type === "finished") {
        if (writerFinishedResolve) {
          const r = writerFinishedResolve;
          writerFinishedResolve = null;
          writerFinishedReject = null;
          r();
        }
      } else if (m?.type === "error") {
        const err = new Error(m.message || "OPFS writer worker error");
        if (!decodeError) decodeError = err;
        if (writerSlotResolve) {
          const r = writerSlotResolve;
          writerSlotResolve = null;
          r();
        }
        if (writerFinishedReject) {
          const rej = writerFinishedReject;
          writerFinishedResolve = null;
          writerFinishedReject = null;
          rej(err);
        }
      }
    };
  }

  const processSuperBlock = async (
    sbIdxForBlock: number,
    netMs = 0,
    vidMs = 0,
    slot: 0 | 1 = 0,
    vidModeLabel: "HW" | "SW" = "HW",
    inStats?: SbInputStats
  ): Promise<void> => {
    const tLdpc0 = performance.now();
    let ldpcMs = 0;
    const sbOut = new Uint8Array(V2_SB_CAP_BYTES);
    // Early-exit WGSL LDPC exits converged codewords at iter 0..4, so maxIter=24
    // only spends extra work on hard codewords while slashing RS erasure counts ~30x.
    const iterSchedule = gpuV2 ? [24, 48, 80] : [24, 50];
    let rsRepairedCount = 0;
    let rsCpuMs = 0;
    let decodedOk = false;
    let lastFailCw = -1;

    for (let attempt = 0; attempt < iterSchedule.length; attempt++) {
      const iterLimit = iterSchedule[attempt];
      const hasMoreAttempts = attempt + 1 < iterSchedule.length;
      const tAttemptLdpc0 = performance.now();
      // 1) Deinterleave algebraic coprime stride + decode 3,397 QC-IRA-LDPC codewords (WebGPU or CPU fallback)
      if (gpuV2) {
        const gTim = await gpuV2.decodeSuperBlockLdpc(infoBytes, ldpcFailed, rsHasErr, iterLimit, slot);
        ldpcMs += gTim.ldpcMs;
        lastLdpcMs = ldpcMs;
      } else if (qc && sbLlrs && cwLlr) {
        rsHasErr.fill(1);
        for (let cwIdx = 0; cwIdx < V2_N_LDPC_PER_SB; cwIdx++) {
          const baseI = cwIdx * V2_LDPC_N;
          for (let b = 0; b < V2_LDPC_N; b++) {
            const idx = ((baseI + b) * stride) % V2_SB_RAW_BITS;
            cwLlr[b] = sbLlrs[idx];
          }
          const ok = qc.decodeOne(cwLlr, infoBytes, cwIdx * kBytes, iterLimit, 0.75);
          ldpcFailed[cwIdx] = ok ? 0 : 1;
        }
        ldpcMs += performance.now() - tAttemptLdpc0;
      }
      const tAttemptRs0 = performance.now();

      // 2) Outer Syndrome-Guided Erasure RS(255, 245) — GPU already verified 0-syndrome codewords!
      let outPos = 0;
      let attemptRepaired = 0;
      let attemptCorrected = 0;
      let attemptOk = true;
      for (let i = 0; i < V2_N_RS_PER_SB; i++) {
        if (gpuV2 && rsHasErr[i] === 0) {
          for (let sym = 0; sym < V2_RS_K; sym++) {
            sbOut[outPos + sym] = infoBytes[sym * V2_N_RS_PER_SB + i];
          }
          outPos += V2_RS_K;
          continue;
        }
        attemptRepaired++;
        const erasePos: number[] = [];
        for (let sym = 0; sym < V2_RS_NSIZE; sym++) {
          const flatPos = sym * V2_N_RS_PER_SB + i;
          rsCw[sym] = infoBytes[flatPos];
          if (ldpcFailed[Math.floor(flatPos / kBytes)] !== 0) {
            erasePos.push(sym);
          }
        }
        // Guard against silent RS(255,245) miscorrection when erasure count approaches nsym=10:
        // if we still have higher-iteration LDPC attempts left, retry LDPC instead of risking miscorrection.
        if (hasMoreAttempts && erasePos.length > 4) {
          lastFailCw = i;
          attemptOk = false;
          break;
        }
        const nErr = rsDecodeWithErasures(rsCw, rsNsym, erasePos);
        if (nErr < 0 || (hasMoreAttempts && nErr > 4)) {
          lastFailCw = i;
          attemptOk = false;
          break;
        }
        attemptCorrected += nErr;
        sbOut.set(rsCw.subarray(0, V2_RS_K), outPos);
        outPos += V2_RS_K;
      }
      rsCpuMs += performance.now() - tAttemptRs0;

      if (attemptOk) {
        rsRepairedCount = attemptRepaired;
        totalRsCorrected += attemptCorrected;
        decodedOk = true;
        break;
      }
    }

    if (!decodedOk) {
      throw new Error(`v2-4K RS decode failed at super-block ${sbIdxForBlock}, codeword ${lastFailCw}`);
    }

    // 3) Hand off decoded Super-Block to dedicated OPFS/VS2Z writer worker (zero-copy transfer, bounded queue)
    if (isCoordinator && writerWorker) {
      while (writerInflight >= MAX_WRITER_INFLIGHT && !decodeError) {
        await new Promise<void>((res) => {
          writerSlotResolve = res;
        });
      }
      if (decodeError) throw decodeError;
      const meta: PendingWriterMeta = {
        sbIdx: sbIdxForBlock,
        netMs,
        vidMs,
        ldpcMs,
        rsCpuMs,
        rsRepairedCount,
        vidModeLabel,
        writerQueueDepth: writerInflight,
        inStats,
      };
      pendingWriterMeta.set(sbIdxForBlock, meta);
      writerInflight++;
      writerWorker.postMessage(
        {
          type: "sb",
          sbIdx: sbIdxForBlock,
          buffer: sbOut.buffer,
          byteLength: sbOut.byteLength,
        },
        [sbOut.buffer]
      );
      return;
    }

    // Fallback: in-worker sequential write
    const writerQueueDepth = pendingSbs.size;
    if (isCoordinator) {
      enqueueDecodedSb(sbIdxForBlock, sbOut);
      await writeChain;
    } else if (v2SinkPort) {
      v2SinkPort.postMessage(
        { type: "v2_sb_data", sbIdx: sbIdxForBlock, buffer: sbOut.buffer },
        [sbOut.buffer]
      );
    }
    finalizeCompletedSb(
      sbIdxForBlock,
      nowEpochMs(),
      writer ? writer.getBytesWritten() : latestBytesWritten,
      {
        sbIdx: sbIdxForBlock,
        netMs,
        vidMs,
        ldpcMs,
        rsCpuMs,
        rsRepairedCount,
        vidModeLabel,
        writerQueueDepth,
        inStats,
      },
      lastVs2zTiming,
      sbIdxForBlock + 1 === totalSbsExpected
    );
  };

  let isPerSegmentHls = false;
  let progressiveFramesSeen = 0;

  const handleFrame = (frame: VideoFrame) => {
    pendingFrames++;
    const work = async () => {
      try {
        if (isPerSegmentHls) {
          const payloadFidx = currentSbIdx * sbFrames + sbLocalFrame;
          if (gpuV2) {
            await gpuV2.ingestFrame(frame, payloadFidx, sbLocalFrame);
          } else if (sbLlrs) {
            const neededSize = frame.allocationSize();
            if (reusableFrameBuf.byteLength < neededSize) {
              reusableFrameBuf = new Uint8Array(neededSize);
            }
            const layout = await frame.copyTo(reusableFrameBuf);
            const yStride = layout[0]?.stride ?? frame.codedWidth;
            const yOffset = layout[0]?.offset ?? 0;
            extractV2FrameLlrsFromYPlane(
              reusableFrameBuf.subarray(yOffset),
              yStride,
              payloadFidx,
              sbLlrs,
              sbLocalFrame * V2_BITS_PER_FRAME
            );
          }
          sbLocalFrame++;
          framesSeen++;
        } else {
          const curIdx = progressiveFramesSeen++;
          framesSeen++;
          if (curIdx >= warmupFrames && vs2zReceived < vs2zExpected) {
            const payloadFidx = curIdx - warmupFrames;
            if (gpuV2) {
              await gpuV2.ingestFrame(frame, payloadFidx, sbLocalFrame);
            } else if (sbLlrs) {
              const neededSize = frame.allocationSize();
              if (reusableFrameBuf.byteLength < neededSize) {
                reusableFrameBuf = new Uint8Array(neededSize);
              }
              const layout = await frame.copyTo(reusableFrameBuf);
              const yStride = layout[0]?.stride ?? frame.codedWidth;
              const yOffset = layout[0]?.offset ?? 0;
              extractV2FrameLlrsFromYPlane(
                reusableFrameBuf.subarray(yOffset),
                yStride,
                payloadFidx,
                sbLlrs,
                sbLocalFrame * V2_BITS_PER_FRAME
              );
            }
            sbLocalFrame++;

            if (sbLocalFrame === sbFrames) {
              sbLocalFrame = 0;
              await processSuperBlock(currentSbIdx);
              currentSbIdx++;
            }
          }
        }

        const now = performance.now();
        if (now - lastProgressMs > 250 || framesSeen === shard.frames) {
          lastProgressMs = now;
          const elapsedSec = Math.max(0.001, (now - decodeStartMs) / 1000);
          post({
            type: "progress",
            shardIndex,
            totalShards,
            shardId: shard.id,
            status: "decoding",
            framesDecoded: framesSeen,
            totalFrames: shard.frames,
            fps: Math.round((framesSeen / elapsedSec) * 10) / 10,
            rsCorrectedBytes: totalRsCorrected,
            verifiedShards: verifiedSoFar,
            cachedShards: cachedSoFar,
            decodeBackend: gpuV2 ? "webgpu" : "cpu",
            timingNote: lastTimingNote || undefined,
          });
        }
      } catch (err) {
        if (!decodeError) {
          decodeError = err instanceof Error ? err : new Error(String(err));
        }
      } finally {
        frame.close();
        pendingFrames--;
        notifyFrameDone();
      }
    };
    frameQueue = frameQueue.then(work);
  };

  try {
    interface FetchResult {
      data: ArrayBuffer;
      fetchTotalMs: number;
      retries: number;
      timeouts: number;
      bytes: number;
    }

    const fetchWithRetryStats = async (url: string, retries = 6, timeoutMs = 15000): Promise<FetchResult> => {
      let lastErr: unknown = null;
      const tStart = performance.now();
      let retryCount = 0;
      let timeoutCount = 0;
      for (let attempt = 0; attempt < retries; attempt++) {
        if (attempt > 0) retryCount++;
        const ctrl = new AbortController();
        const timer = setTimeout(() => {
          timeoutCount++;
          ctrl.abort();
        }, timeoutMs);
        try {
          const r = await fetch(url, { mode: "cors", referrerPolicy: "no-referrer", signal: ctrl.signal });
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          const ab = await r.arrayBuffer();
          clearTimeout(timer);
          return {
            data: ab,
            fetchTotalMs: performance.now() - tStart,
            retries: retryCount,
            timeouts: timeoutCount,
            bytes: ab.byteLength,
          };
        } catch (err) {
          clearTimeout(timer);
          lastErr = err;
          if (attempt + 1 < retries) {
            await new Promise((res) => setTimeout(res, 300 * (attempt + 1)));
          }
        }
      }
      throw new Error(`Failed to fetch ${url}: ${lastErr instanceof Error ? lastErr.message : String(lastErr)}`);
    };

    const fetchWithRetry = async (url: string, retries = 4, timeoutMs = 8000): Promise<ArrayBuffer> => {
      return (await fetchWithRetryStats(url, retries, timeoutMs)).data;
    };

    const resolveUpstreamUrl = (rawShardUrl: string): { isProxied: boolean; upstream: string } => {
      try {
        const parsed = new URL(rawShardUrl, self.location.origin);
        const proxied = parsed.searchParams.get("url");
        if (proxied) return { isProxied: true, upstream: proxied };
        return { isProxied: false, upstream: parsed.toString() };
      } catch {
        return { isProxied: false, upstream: rawShardUrl };
      }
    };

    const { isProxied, upstream } = resolveUpstreamUrl(shard.url);
    const isHls = upstream.includes(".m3u8");

    const mp4boxFile = MP4Box.createFile();
    let decoderConfig: VideoDecoderConfig | null = null;
    let totalSamplesExtracted = 0;
    let pendingChunks: EncodedVideoChunk[] = [];

    mp4boxFile.onError = (e: string) => {
      if (!decodeError) decodeError = new Error(`MP4Box error: ${e}`);
    };
    mp4boxFile.onReady = (info: MP4Box.Movie) => {
      const videoTrack = info.videoTracks[0];
      if (!videoTrack) {
        decodeError = new Error("No video track found in v2-4K stream");
        return;
      }
      const desc = extractAvcDescription(mp4boxFile, videoTrack.id);
      decoderConfig = {
        codec: videoTrack.codec,
        codedWidth: videoTrack.track_width || manifest.codec.w,
        codedHeight: videoTrack.track_height || manifest.codec.h,
        description: desc,
        hardwareAcceleration: "prefer-hardware",
      };
      mp4boxFile.setExtractionOptions(videoTrack.id, null, { nbSamples: 64 });
      mp4boxFile.start();
    };
    mp4boxFile.onSamples = (_id: number, _user: unknown, samples: MP4Box.Sample[]) => {
      for (const s of samples) {
        if (!s.data) continue;
        pendingChunks.push(
          new EncodedVideoChunk({
            type: s.is_sync ? "key" : "delta",
            timestamp: Math.round((s.cts * 1_000_000) / s.timescale),
            duration: Math.round((s.duration * 1_000_000) / s.timescale),
            data: s.data,
          })
        );
      }
      totalSamplesExtracted += samples.length;
      if (samples.length > 0) {
        mp4boxFile.releaseUsedSamples(_id, totalSamplesExtracted);
      }
    };

    const ensureDecoderConfigured = () => {
      if (!videoDecoder) {
        if (!decoderConfig) throw new Error("Failed to extract v2-4K VideoDecoderConfig");
        videoDecoder = new VideoDecoder({
          output: handleFrame,
          error: (err) => {
            decodeError = err instanceof Error ? err : new Error(String(err));
          },
        });
        videoDecoder.configure(decoderConfig);
      }
    };

    const drainPendingChunks = async () => {
      ensureDecoderConfigured();
      const batch = pendingChunks;
      pendingChunks = [];
      for (const chunk of batch) {
        if (decodeError) throw decodeError;
        while (videoDecoder!.decodeQueueSize > 8 || pendingFrames > 4) {
          await new Promise<void>((r) => {
            pendingResolve = r;
            setTimeout(r, 10);
          });
        }
        if (decodeError) throw decodeError;
        videoDecoder!.decode(chunk);
      }
    };

    if (isHls) {
      const m3u8Resp = await fetch(shard.url, { mode: "cors", referrerPolicy: "no-referrer" });
      if (!m3u8Resp.ok) {
        throw new Error(`Failed to fetch v2 HLS playlist: HTTP ${m3u8Resp.status}`);
      }
      const m3u8Text = await m3u8Resp.text();
      const wrapUrl = (relOrAbs: string) => {
        const abs = new URL(relOrAbs, upstream).toString();
        return isProxied ? `/proxy?url=${encodeURIComponent(abs)}` : abs;
      };

      let initUrl: string | null = null;
      const segUrls: string[] = [];
      for (const rawLine of m3u8Text.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line) continue;
        if (line.startsWith("#EXT-X-MAP:")) {
          const m = line.match(/URI="([^"]+)"/);
          if (m) initUrl = wrapUrl(m[1]);
        } else if (!line.startsWith("#")) {
          segUrls.push(wrapUrl(line));
        }
      }
      if (!initUrl || segUrls.length === 0) {
        throw new Error("Invalid v2 HLS fMP4 playlist (missing EXT-X-MAP or segments)");
      }

      const initRaw = await fetchWithRetry(initUrl);

      // Extract VideoDecoderConfig once from init.mp4
      const initProbe = MP4Box.createFile();
      initProbe.onError = (e: string) => {
        if (!decodeError) decodeError = new Error(`MP4Box init error: ${e}`);
      };
      initProbe.onReady = (info: MP4Box.Movie) => {
        const videoTrack = info.videoTracks[0];
        if (!videoTrack) {
          decodeError = new Error("No video track found in v2-4K init segment");
          return;
        }
        const desc = extractAvcDescription(initProbe, videoTrack.id);
        decoderConfig = {
          codec: videoTrack.codec,
          codedWidth: videoTrack.track_width || manifest.codec.w,
          codedHeight: videoTrack.track_height || manifest.codec.h,
          description: desc,
          hardwareAcceleration: "prefer-hardware",
        };
      };
      const initProbeBuf = initRaw.slice(0) as MP4Box.MP4BoxBuffer;
      initProbeBuf.fileStart = 0;
      initProbe.appendBuffer(initProbeBuf);
      if (decodeError) throw decodeError;
      ensureDecoderConfigured();

      // Each 3-second .m4s segment is an independent 18-frame Super-Block!
      // Skip warmup segments (0, 1) and stride across parallel workers (w, w+W, w+2W, ...)
      isPerSegmentHls = true;
      const warmupSegs = Math.round(warmupFrames / sbFrames);
      const mySbIndices: number[] = [];
      for (let sb = v2WorkerIndex; sb < totalSbsExpected; sb += v2WorkerCount) {
        if (warmupSegs + sb < segUrls.length) {
          mySbIndices.push(sb);
        }
      }

      const PREFETCH = 6;
      const inflight = new Map<number, Promise<FetchResult>>();
      const startFetch = (listIdx: number) => {
        if (listIdx < mySbIndices.length && !inflight.has(listIdx)) {
          const segIdx = warmupSegs + mySbIndices[listIdx];
          inflight.set(listIdx, fetchWithRetryStats(segUrls[segIdx]));
        }
      };
      for (let p = 0; p < Math.min(PREFETCH, mySbIndices.length); p++) startFetch(p);

      const demuxSingleSegment = (segRaw: ArrayBuffer): EncodedVideoChunk[] => {
        const segMp4 = MP4Box.createFile();
        const segChunks: EncodedVideoChunk[] = [];
        segMp4.onError = (e: string) => {
          if (!decodeError) decodeError = new Error(`MP4Box segment error: ${e}`);
        };
        segMp4.onReady = (info: MP4Box.Movie) => {
          const vt = info.videoTracks[0];
          if (vt) {
            segMp4.setExtractionOptions(vt.id, null, { nbSamples: 64 });
            segMp4.start();
          }
        };
        segMp4.onSamples = (_id: number, _user: unknown, samples: MP4Box.Sample[]) => {
          for (const s of samples) {
            if (!s.data) continue;
            segChunks.push(
              new EncodedVideoChunk({
                type: s.is_sync ? "key" : "delta",
                timestamp: Math.round((s.cts * 1_000_000) / s.timescale),
                duration: Math.round((s.duration * 1_000_000) / s.timescale),
                data: s.data,
              })
            );
          }
        };
        const ib = initRaw.slice(0) as MP4Box.MP4BoxBuffer;
        ib.fileStart = 0;
        segMp4.appendBuffer(ib);
        const sb = segRaw as MP4Box.MP4BoxBuffer;
        sb.fileStart = ib.byteLength;
        segMp4.appendBuffer(sb);
        segMp4.flush();
        return segChunks;
      };

      // Zero-flush continuous pipeline with 2-segment pre-feed, double-buffered WebGPU LDPC overlap,
      // and optional automatic failover to multi-threaded SW H.264 if foreground NVDEC throttles.
      const readyFrames: VideoFrame[] = [];
      let frameAvailResolve: (() => void) | null = null;
      let usingSwVideo = experiments.videoMode === "sw";
      let slowHwStreak = 0;

      const createHlsDecoder = (hwAccel: "prefer-hardware" | "prefer-software"): VideoDecoder => {
        const dec = new VideoDecoder({
          output: (frame) => {
            readyFrames.push(frame);
            if (frameAvailResolve) {
              const r = frameAvailResolve;
              frameAvailResolve = null;
              r();
            }
          },
          error: (err) => {
            decodeError = err instanceof Error ? err : new Error(String(err));
            if (frameAvailResolve) {
              const r = frameAvailResolve;
              frameAvailResolve = null;
              r();
            }
          },
        });
        dec.configure({
          ...decoderConfig!,
          hardwareAcceleration: hwAccel,
          optimizeForLatency:
            hwAccel === "prefer-hardware" ? experiments.optimizeForLatency : false,
        });
        return dec;
      };

      let hlsDecoder = createHlsDecoder(usingSwVideo ? "prefer-software" : "prefer-hardware");
      // Close the unused default videoDecoder created by ensureDecoderConfigured
      if (videoDecoder) {
        (videoDecoder as VideoDecoder).close();
        videoDecoder = null;
      }

      interface CachedSeg {
        chunks: EncodedVideoChunk[];
        fetchTotalMs: number;
        retries: number;
        timeouts: number;
        bytes: number;
        demuxMs: number;
      }
      const demuxedCache = new Map<number, CachedSeg>();
      const getDemuxedSeg = async (
        idx: number
      ): Promise<{ seg: CachedSeg; netWaitMs: number; demuxMs: number }> => {
        const cached = demuxedCache.get(idx);
        if (cached) return { seg: cached, netWaitMs: 0, demuxMs: 0 };
        startFetch(idx);
        startFetch(idx + PREFETCH);
        const tF0 = performance.now();
        const fRes = await inflight.get(idx)!;
        inflight.delete(idx);
        const netWaitMs = performance.now() - tF0;
        const tD0 = performance.now();
        const chunks = demuxSingleSegment(fRes.data);
        const demuxMs = performance.now() - tD0;
        const seg: CachedSeg = {
          chunks,
          fetchTotalMs: fRes.fetchTotalMs,
          retries: fRes.retries,
          timeouts: fRes.timeouts,
          bytes: fRes.bytes,
          demuxMs,
        };
        demuxedCache.set(idx, seg);
        return { seg, netWaitMs, demuxMs };
      };

      let nextSegToFeed = 0;
      const feedSegIfNeeded = async (
        targetUpToExclusive: number
      ): Promise<{
        netWaitMs: number;
        demuxMs: number;
        fetchTotalMs: number;
        retries: number;
        timeouts: number;
        bytes: number;
      }> => {
        let totalNetWait = 0;
        let totalDemux = 0;
        let totalFetch = 0;
        let totalRetries = 0;
        let totalTimeouts = 0;
        let totalBytes = 0;
        while (nextSegToFeed < targetUpToExclusive) {
          if (nextSegToFeed < mySbIndices.length) {
            const { seg, netWaitMs, demuxMs } = await getDemuxedSeg(nextSegToFeed);
            totalNetWait += netWaitMs;
            totalDemux += demuxMs;
            totalFetch += seg.fetchTotalMs;
            totalRetries += seg.retries;
            totalTimeouts += seg.timeouts;
            totalBytes += seg.bytes;
            for (const ch of seg.chunks) {
              if (decodeError) throw decodeError;
              hlsDecoder.decode(ch);
            }
            nextSegToFeed++;
          } else if (nextSegToFeed === mySbIndices.length) {
            nextSegToFeed++;
            hlsDecoder.flush().catch(() => {});
          } else {
            break;
          }
        }
        return {
          netWaitMs: totalNetWait,
          demuxMs: totalDemux,
          fetchTotalMs: totalFetch,
          retries: totalRetries,
          timeouts: totalTimeouts,
          bytes: totalBytes,
        };
      };

      try {
        // Prime 2 full segments (36 chunks) so HW NVDEC and SW FFmpeg thread pools never starve
        if (mySbIndices.length > 0) {
          await feedSegIfNeeded(Math.min(2, mySbIndices.length + 1));
        }

        let prevSbTask: Promise<void> | null = null;

        for (let listIdx = 0; listIdx < mySbIndices.length; listIdx++) {
          if (decodeError) throw decodeError;
          const sbIdxNow = mySbIndices[listIdx];
          const slot: 0 | 1 = (listIdx & 1) as 0 | 1;
          const sbStartAt = nowEpochMs();
          const visAtStart = workerWindowState.visibilityState;
          const focusAtStart = workerWindowState.hasFocus;
          // Capture the video mode that ACTUALLY decodes this SB before any failover switch!
          const blockVideoMode: "hw" | "sw" = usingSwVideo ? "sw" : "hw";
          const blockModeLabel: "HW" | "SW" = usingSwVideo ? "SW" : "HW";
          const tVid0 = performance.now();

          // Don't block consuming already-ready frames on fetching the next segment!
          let feedStats = {
            netWaitMs: 0,
            demuxMs: 0,
            fetchTotalMs: 0,
            retries: 0,
            timeouts: 0,
            bytes: 0,
          };
          if (nextSegToFeed <= listIdx || readyFrames.length < sbFrames) {
            feedStats = await feedSegIfNeeded(listIdx + 2);
          } else {
            startFetch(listIdx + 1);
            startFetch(listIdx + PREFETCH);
          }
          const ownSegMeta = demuxedCache.get(listIdx);

          let frameWaitMs = 0;
          let ingestCpuMs = 0;
          let maxDecodeQueue = hlsDecoder.decodeQueueSize;
          let maxReadyFrames = readyFrames.length;

          // Ingest & close each VideoFrame immediately into sbLlrsBufs[slot]
          // (runs IN PARALLEL with prevSbTask's GPU LDPC + CPU RS on the other slot,
          // and with opfs-writer.worker's VS2Z inflate + OPFS writes!)
          for (let lf = 0; lf < sbFrames; lf++) {
            if (hlsDecoder.decodeQueueSize > maxDecodeQueue) {
              maxDecodeQueue = hlsDecoder.decodeQueueSize;
            }
            if (readyFrames.length > maxReadyFrames) {
              maxReadyFrames = readyFrames.length;
            }
            if (readyFrames.length === 0 && !decodeError) {
              const tFw0 = performance.now();
              while (readyFrames.length === 0 && !decodeError) {
                await new Promise<void>((res) => {
                  frameAvailResolve = res;
                });
              }
              frameWaitMs += performance.now() - tFw0;
            }
            if (decodeError) throw decodeError;
            if (readyFrames.length > maxReadyFrames) {
              maxReadyFrames = readyFrames.length;
            }
            const frame = readyFrames.shift()!;
            const tIng0 = performance.now();
            try {
              const payloadFidx = sbIdxNow * sbFrames + lf;
              if (gpuV2) {
                await gpuV2.ingestFrame(frame, payloadFidx, lf, slot);
              } else if (sbLlrs) {
                const neededSize = frame.allocationSize();
                if (reusableFrameBuf.byteLength < neededSize) {
                  reusableFrameBuf = new Uint8Array(neededSize);
                }
                const layout = await frame.copyTo(reusableFrameBuf);
                const yStride = layout[0]?.stride ?? frame.codedWidth;
                const yOffset = layout[0]?.offset ?? 0;
                extractV2FrameLlrsFromYPlane(
                  reusableFrameBuf.subarray(yOffset),
                  yStride,
                  payloadFidx,
                  sbLlrs,
                  lf * V2_BITS_PER_FRAME
                );
              }
            } finally {
              frame.close();
            }
            ingestCpuMs += performance.now() - tIng0;
            framesSeen++;
          }
          const vidMs = Math.max(0, performance.now() - tVid0 - feedStats.netWaitMs);
          demuxedCache.delete(listIdx);

          // Wait for previous SB's LDPC/RS handoff to finish before launching this SB's LDPC
          if (prevSbTask) {
            await prevSbTask;
            prevSbTask = null;
          }

          let modeSwitchReason: string | undefined;
          // Auto failover ONLY when VideoDecoder itself is throttled (frameWaitMs > 400ms) while GPU LDPC is healthy (< 300ms)
          if (experiments.videoMode === "auto" && !usingSwVideo) {
            if (frameWaitMs > 400 && lastLdpcMs < 300) {
              slowHwStreak++;
              if (slowHwStreak >= 3 && listIdx + 1 < mySbIndices.length) {
                usingSwVideo = true;
                modeSwitchReason = `auto_hw_to_sw_after_sb_${sbIdxNow}_frameWaitMs_${Math.round(frameWaitMs)}`;
                for (const f of readyFrames) f.close();
                readyFrames.length = 0;
                if (hlsDecoder.state !== "closed") hlsDecoder.close();
                hlsDecoder = createHlsDecoder("prefer-software");
                nextSegToFeed = listIdx + 1;
              }
            } else {
              slowHwStreak = 0;
            }
          }

          const sbInStats: SbInputStats = {
            startAt: sbStartAt,
            visAtStart,
            focusAtStart,
            requestedVideoMode: blockVideoMode,
            fetchTotalMs: ownSegMeta ? ownSegMeta.fetchTotalMs : feedStats.fetchTotalMs,
            netWaitMs: feedStats.netWaitMs,
            fetchRetries: ownSegMeta ? ownSegMeta.retries : feedStats.retries,
            fetchTimeouts: ownSegMeta ? ownSegMeta.timeouts : feedStats.timeouts,
            fetchBytes: ownSegMeta ? ownSegMeta.bytes : feedStats.bytes,
            demuxMs: ownSegMeta ? ownSegMeta.demuxMs : feedStats.demuxMs,
            frameWaitMs,
            maxDecodeQueue,
            maxReadyFrames,
            ingestCpuMs,
            gpuWaitMs: 0,
            vidWallMs: vidMs,
            modeSwitchReason,
          };

          if (gpuV2) {
            prevSbTask = processSuperBlock(sbIdxNow, feedStats.netWaitMs, vidMs, slot, blockModeLabel, sbInStats);
          } else {
            await processSuperBlock(sbIdxNow, feedStats.netWaitMs, vidMs, slot, blockModeLabel, sbInStats);
          }
        }

        if (prevSbTask) {
          await prevSbTask;
          prevSbTask = null;
        }
        // Wait for dedicated OPFS/VS2Z writer worker to flush and close cleanly before completing!
        if (writerWorker && !decodeError) {
          await new Promise<void>((resolve, reject) => {
            writerFinishedResolve = resolve;
            writerFinishedReject = reject;
            writerWorker!.postMessage({ type: "finish" });
          });
        }
      } finally {
        for (const f of readyFrames) f.close();
        readyFrames.length = 0;
        if (hlsDecoder.state !== "closed") hlsDecoder.close();
      }

      if (isCoordinator && !writerWorker && nextSbToWrite < totalSbsExpected && !decodeError) {
        await new Promise<void>((resolve) => {
          allSbsDoneResolve = resolve;
          if (nextSbToWrite >= totalSbsExpected) resolve();
        });
      }
      await writeChain;
    } else {
      const mp4ArrayBuffer = await fetchWithRetry(shard.url);
      const buf = mp4ArrayBuffer as MP4Box.MP4BoxBuffer;
      buf.fileStart = 0;
      mp4boxFile.appendBuffer(buf);
      mp4boxFile.flush();
      await drainPendingChunks();
    }

    const activeDecoder = videoDecoder as VideoDecoder | null;
    if (activeDecoder) {
      await activeDecoder.flush();
      await frameQueue;
      activeDecoder.close();
    }
    if (decodeError) throw decodeError;
  } finally {
    gpuV2?.destroy();
    if (writerWorker) {
      writerWorker.terminate();
      writerWorker = null;
    }
    if (writer) await writer.close();
  }

  return { rsCorrectedBytes: totalRsCorrected };
}

self.onmessage = async (
  event: MessageEvent<{
    type: string;
    manifest?: XManifest;
    manifestKey?: string;
    shardIndices?: number[];
    saveManifest?: boolean;
    v2WorkerIndex?: number;
    v2WorkerCount?: number;
    v2SinkPort?: MessagePort;
    v2SourcePorts?: MessagePort[];
    perfEnabled?: boolean;
    runId?: string;
    experiments?: PerfExperiments;
    ts?: number;
    visibilityState?: string;
    hasFocus?: boolean;
  }>
) => {
  if (event.data?.type === "window_state") {
    workerWindowState.visibilityState = event.data.visibilityState ?? workerWindowState.visibilityState;
    workerWindowState.hasFocus = event.data.hasFocus ?? workerWindowState.hasFocus;
    workerWindowState.lastChangeTs = event.data.ts ?? nowEpochMs();
    return;
  }

  const {
    type,
    manifest,
    manifestKey,
    shardIndices,
    saveManifest = true,
    v2WorkerIndex = 0,
    v2WorkerCount = 1,
    v2SinkPort,
    v2SourcePorts,
    perfEnabled = false,
    runId = "",
    experiments = { videoMode: "auto", uiMode: "normal", optimizeForLatency: true },
  } = event.data;
  if (type !== "start" || !manifest || !manifestKey) return;

  const t0 = performance.now();
  let verifiedShards = 0;
  let cachedShards = 0;
  let totalRsCorrectedBytes = 0;

  try {
    if (typeof VideoDecoder === "undefined") {
      throw new Error("WebCodecs VideoDecoder API is not available in this browser.");
    }

    const totalShards = manifest.shards.length;
    const indicesToProcess =
      shardIndices ?? Array.from({ length: totalShards }, (_, idx) => idx);

    for (const i of indicesToProcess) {
      const shard = manifest.shards[i];
      const alreadyValid = await isShardCachedAndValid(
        manifestKey,
        shard.id,
        manifest.v === 2 ? manifest.total_bytes : shard.size,
        shard.sha256
      );

      if (alreadyValid) {
        cachedShards++;
        verifiedShards++;
        post({
          type: "progress",
          shardIndex: i,
          totalShards,
          shardId: shard.id,
          status: "cached",
          framesDecoded: shard.frames,
          totalFrames: shard.frames,
          fps: 0,
          rsCorrectedBytes: 0,
          verifiedShards,
          cachedShards,
          lastShardSha256: shard.sha256,
        });
        continue;
      }

      if (manifest.v === 2) {
        const v2Res = await decodeV2ShardToOpfs(
          manifest,
          manifestKey,
          shard,
          i,
          totalShards,
          verifiedShards,
          cachedShards,
          v2WorkerIndex,
          v2WorkerCount,
          v2SinkPort,
          v2SourcePorts,
          perfEnabled,
          runId,
          experiments
        );
        verifiedShards++;
        totalRsCorrectedBytes += v2Res.rsCorrectedBytes;

        if (v2WorkerIndex === 0) {
          post({
            type: "progress",
            shardIndex: i,
            totalShards,
            shardId: shard.id,
            status: "done",
            framesDecoded: shard.frames,
            totalFrames: shard.frames,
            fps: 0,
            rsCorrectedBytes: v2Res.rsCorrectedBytes,
            verifiedShards,
            cachedShards,
            lastShardSha256: shard.sha256,
          });
        }
        continue;
      }

      const result = await decodeShardMp4(
        shard,
        i,
        totalShards,
        manifest.codec.b,
        manifest.codec.rs,
        verifiedShards,
        cachedShards
      );

      await writeVerifiedShard(manifestKey, shard.id, result.data);
      verifiedShards++;
      totalRsCorrectedBytes += result.rsCorrectedBytes;

      post({
        type: "progress",
        shardIndex: i,
        totalShards,
        shardId: shard.id,
        status: "done",
        framesDecoded: shard.frames,
        totalFrames: shard.frames,
        fps: 0,
        rsCorrectedBytes: result.rsCorrectedBytes,
        verifiedShards,
        cachedShards,
        lastShardSha256: result.sha256,
      });
    }

    if (saveManifest) {
      await saveManifestToOpfs(manifestKey, manifest);
    }

    post({
      type: "complete",
      manifestKey,
      instantBoot: cachedShards === indicesToProcess.length,
      totalRsCorrectedBytes,
      totalDurationMs: Math.round(performance.now() - t0),
      verifiedShards,
    });
  } catch (err) {
    post({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
