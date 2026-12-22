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
  vs2zDecompressBlock,
} from "../lib/v2-protocol";
import { WebGpuFrameExtractor } from "../lib/webgpu-decoder";
import { WebGpuV2Decoder } from "../lib/webgpu-v2-decoder";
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
  cachedSoFar: number
): Promise<{ rsCorrectedBytes: number }> {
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
  const sbOut = new Uint8Array(V2_SB_CAP_BYTES);

  const writer = await openStreamingShardWriter(manifestKey, shard.id);
  const vs2zExpected = manifest.vs2z_bytes ?? shard.size;
  let vs2zReceived = 0;
  let vs2zBuf = new Uint8Array(0);
  let vs2zHeaderParsed = false;
  let vs2zBlocksLeft = 0;

  let framesSeen = 0;
  let sbLocalFrame = 0;
  let sbIdx = 0;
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

  const feedVs2zBytes = async (chunk: Uint8Array) => {
    const merged = new Uint8Array(vs2zBuf.byteLength + chunk.byteLength);
    merged.set(vs2zBuf, 0);
    merged.set(chunk, vs2zBuf.byteLength);
    vs2zBuf = merged;

    let pos = 0;
    if (!vs2zHeaderParsed) {
      if (vs2zBuf.byteLength < 20) return;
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

    while (vs2zBlocksLeft > 0 && vs2zBuf.byteLength - pos >= 9) {
      const dv = new DataView(vs2zBuf.buffer, vs2zBuf.byteOffset + pos, 9);
      const xformId = dv.getUint8(0);
      const rawLen = dv.getUint32(1, true);
      const compLen = dv.getUint32(5, true);
      if (vs2zBuf.byteLength - pos < 9 + compLen) break;
      const compSlice = vs2zBuf.subarray(pos + 9, pos + 9 + compLen);
      const rawBlock = await vs2zDecompressBlock(xformId, rawLen, compSlice);
      await writer.writeChunk(rawBlock);
      pos += 9 + compLen;
      vs2zBlocksLeft--;
    }

    if (pos > 0) {
      vs2zBuf = vs2zBuf.slice(pos);
    }
  };

  const processSuperBlock = async () => {
    // 1) Deinterleave algebraic coprime stride + decode 3,397 QC-IRA-LDPC codewords (WebGPU or CPU fallback)
    if (gpuV2) {
      await gpuV2.decodeSuperBlockLdpc(infoBytes, ldpcFailed, rsHasErr, 35);
    } else if (qc && sbLlrs && cwLlr) {
      rsHasErr.fill(1);
      for (let cwIdx = 0; cwIdx < V2_N_LDPC_PER_SB; cwIdx++) {
        const baseI = cwIdx * V2_LDPC_N;
        for (let b = 0; b < V2_LDPC_N; b++) {
          const idx = ((baseI + b) * stride) % V2_SB_RAW_BITS;
          cwLlr[b] = sbLlrs[idx];
        }
        const ok = qc.decodeOne(cwLlr, infoBytes, cwIdx * kBytes, 35, 0.75);
        ldpcFailed[cwIdx] = ok ? 0 : 1;
      }
    }

    // 2) Outer Syndrome-Guided Erasure RS(255, 245) — GPU already verified 0-syndrome codewords!
    let outPos = 0;
    for (let i = 0; i < V2_N_RS_PER_SB; i++) {
      if (gpuV2 && rsHasErr[i] === 0) {
        for (let sym = 0; sym < V2_RS_K; sym++) {
          sbOut[outPos + sym] = infoBytes[sym * V2_N_RS_PER_SB + i];
        }
        outPos += V2_RS_K;
        continue;
      }
      const erasePos: number[] = [];
      for (let sym = 0; sym < V2_RS_NSIZE; sym++) {
        const flatPos = sym * V2_N_RS_PER_SB + i;
        rsCw[sym] = infoBytes[flatPos];
        if (ldpcFailed[Math.floor(flatPos / kBytes)] !== 0) {
          erasePos.push(sym);
        }
      }
      const nErr = rsDecodeWithErasures(rsCw, rsNsym, erasePos);
      if (nErr < 0) {
        throw new Error(`v2-4K RS decode failed at super-block ${sbIdx}, codeword ${i}`);
      }
      totalRsCorrected += nErr;
      sbOut.set(rsCw.subarray(0, V2_RS_K), outPos);
      outPos += V2_RS_K;
    }

    // 3) Stream-decompress VS2Z blocks straight to OPFS
    const take = Math.min(V2_SB_CAP_BYTES, vs2zExpected - vs2zReceived);
    if (take > 0) {
      await feedVs2zBytes(sbOut.subarray(0, take));
      vs2zReceived += take;
    }
    sbIdx++;
  };

  const handleFrame = (frame: VideoFrame) => {
    pendingFrames++;
    const work = async () => {
      try {
        const curIdx = framesSeen++;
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
            const ySlice = reusableFrameBuf.subarray(yOffset);

            extractV2FrameLlrsFromYPlane(
              ySlice,
              yStride,
              payloadFidx,
              sbLlrs,
              sbLocalFrame * V2_BITS_PER_FRAME
            );
          }
          sbLocalFrame++;

          if (sbLocalFrame === sbFrames) {
            sbLocalFrame = 0;
            await processSuperBlock();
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
    const fetchWithRetry = async (url: string, retries = 3): Promise<ArrayBuffer> => {
      let lastErr: unknown = null;
      for (let attempt = 0; attempt < retries; attempt++) {
        try {
          const r = await fetch(url, { mode: "cors" });
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return await r.arrayBuffer();
        } catch (err) {
          lastErr = err;
          if (attempt + 1 < retries) {
            await new Promise((res) => setTimeout(res, 500 * (attempt + 1)));
          }
        }
      }
      throw new Error(`Failed to fetch ${url}: ${lastErr instanceof Error ? lastErr.message : String(lastErr)}`);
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
      const m3u8Resp = await fetch(shard.url, { mode: "cors" });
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

      let fileOffset = 0;
      const initBuf = (await fetchWithRetry(initUrl)) as MP4Box.MP4BoxBuffer;
      initBuf.fileStart = fileOffset;
      fileOffset += initBuf.byteLength;
      mp4boxFile.appendBuffer(initBuf);
      if (decodeError) throw decodeError;
      ensureDecoderConfigured();

      // Stream 3-second fMP4 (.m4s) segments with 8-segment lookahead prefetch
      const PREFETCH = 8;
      const inflight = new Map<number, Promise<ArrayBuffer>>();
      const startFetch = (idx: number) => {
        if (idx < segUrls.length && !inflight.has(idx)) {
          inflight.set(idx, fetchWithRetry(segUrls[idx]));
        }
      };
      for (let p = 0; p < Math.min(PREFETCH, segUrls.length); p++) startFetch(p);

      for (let sIdx = 0; sIdx < segUrls.length; sIdx++) {
        if (decodeError) throw decodeError;
        if (vs2zReceived >= vs2zExpected) break;
        startFetch(sIdx + PREFETCH);
        const segPromise = inflight.get(sIdx)!;
        inflight.delete(sIdx);
        const segBuf = (await segPromise) as MP4Box.MP4BoxBuffer;
        segBuf.fileStart = fileOffset;
        fileOffset += segBuf.byteLength;
        mp4boxFile.appendBuffer(segBuf);
        mp4boxFile.flush();
        await drainPendingChunks();
      }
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
    await writer.close();
  }

  return { rsCorrectedBytes: totalRsCorrected };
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

      if (manifest.v === 2) {
        const v2Res = await decodeV2ShardToOpfs(
          manifest,
          manifestKey,
          shard,
          i,
          totalShards,
          verifiedShards,
          cachedShards
        );
        verifiedShards++;
        totalRsCorrectedBytes += v2Res.rsCorrectedBytes;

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
