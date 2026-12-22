/// <reference lib="webworker" />

import { openStreamingShardWriter } from "../lib/opfs";
import { V2_SB_CAP_BYTES, vs2zDecompressBlockTimed } from "../lib/v2-protocol";

declare const self: DedicatedWorkerGlobalScope;

function nowEpochMs(): number {
  return performance.timeOrigin + performance.now();
}

type WriterInMsg =
  | {
      type: "init";
      manifestKey: string;
      shardId: number;
      vs2zExpected: number;
    }
  | {
      type: "sb";
      sbIdx: number;
      buffer: ArrayBuffer;
      byteLength: number;
    }
  | {
      type: "finish";
    };

let writer: {
  writeChunk(chunk: Uint8Array): Promise<number>;
  getBytesWritten(): number;
  close(): Promise<void>;
} | null = null;

let vs2zExpected = 0;
let vs2zReceived = 0;
let vs2zBuf = new Uint8Array(0);
let vs2zHeaderParsed = false;
let vs2zBlocksLeft = 0;

let queue: Promise<void> = Promise.resolve();
let fatalErr: Error | null = null;

async function feedVs2zChunk(chunk: Uint8Array): Promise<{
  inflateMs: number;
  unshuffleMs: number;
  copyMs: number;
  opfsWriteMs: number;
}> {
  if (!writer) throw new Error("OPFS writer not initialized");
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
      return { inflateMs, unshuffleMs, copyMs, opfsWriteMs };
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

  return { inflateMs, unshuffleMs, copyMs, opfsWriteMs };
}

self.onmessage = (ev: MessageEvent<WriterInMsg>) => {
  const msg = ev.data;
  queue = queue.then(async () => {
    if (fatalErr) return;
    try {
      if (msg.type === "init") {
        vs2zExpected = msg.vs2zExpected;
        vs2zReceived = 0;
        vs2zBuf = new Uint8Array(0);
        vs2zHeaderParsed = false;
        vs2zBlocksLeft = 0;
        writer = await openStreamingShardWriter(msg.manifestKey, msg.shardId);
        self.postMessage({ type: "ready" });
      } else if (msg.type === "sb") {
        const take = Math.min(msg.byteLength, V2_SB_CAP_BYTES, vs2zExpected - vs2zReceived);
        let timings = { inflateMs: 0, unshuffleMs: 0, copyMs: 0, opfsWriteMs: 0 };
        if (take > 0) {
          const view = new Uint8Array(msg.buffer, 0, take);
          timings = await feedVs2zChunk(view);
          vs2zReceived += take;
        }
        self.postMessage({
          type: "sb_done",
          sbIdx: msg.sbIdx,
          doneAt: nowEpochMs(),
          bytesWritten: writer ? writer.getBytesWritten() : 0,
          ...timings,
        });
      } else if (msg.type === "finish") {
        if (writer) {
          await writer.close();
          writer = null;
        }
        self.postMessage({ type: "finished" });
      }
    } catch (err) {
      fatalErr = err instanceof Error ? err : new Error(String(err));
      if (writer) {
        try {
          await writer.close();
        } catch {
          // ignore close error on failure path
        }
        writer = null;
      }
      self.postMessage({ type: "error", message: fatalErr.message });
    }
  });
};
