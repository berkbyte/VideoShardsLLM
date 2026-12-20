/// <reference lib="webworker" />

import * as MP4Box from "mp4box";
import {
  isShardCachedAndValid,
  saveManifestToOpfs,
  writeVerifiedShard,
} from "../lib/opfs";
import { FrameDecoder, sha256Hex } from "../lib/protocol";
import { WebGpuFrameExtractor } from "../lib/webgpu-decoder";
import type {
  DecoderWorkerOutMessage,
  ManifestShardEntry,
  XManifest,
} from "../lib/types";

declare const self: DedicatedWorkerGlobalScope;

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

  const resp = await fetch(shard.url, { mode: "cors" });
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

self.onmessage = async (
  event: MessageEvent<{
    type: string;
    manifest: XManifest;
    manifestKey: string;
    shardIndices?: number[];
    saveManifest?: boolean;
  }>
) => {
  const { type, manifest, manifestKey, shardIndices, saveManifest = true } = event.data;
  if (type !== "start") return;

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
        shard.size,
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
