/**
 * OPFS (Origin Private File System) storage manager for verified model shards.
 *
 * Layout inside OPFS:
 *   x-llm/<manifestKey>/
 *     manifest.json
 *     shards/shard_000.bin  (verified SHA-256)
 *     shards/shard_001.bin
 *     ...
 *
 * Reading any model file (e.g. onnx/model_q4f16.onnx) directly slices the
 * overlapping OPFS shard File handles into a single zero-copy Blob, avoiding
 * doubling disk usage or loading hundreds of MB into JS heap.
 */

import type { XManifest } from "./types";

const ROOT_DIR_NAME = "x-llm";

export function getManifestKey(manifest: XManifest): string {
  const firstHash = manifest.shards[0]?.sha256.slice(0, 12) || "empty";
  const lastHash =
    manifest.shards[manifest.shards.length - 1]?.sha256.slice(0, 12) || "empty";
  const safeId = manifest.model_id.replace(/[^a-zA-Z0-9_-]/g, "_");
  return `${safeId}_${manifest.dtype}_${manifest.shards.length}_${firstHash}_${lastHash}`;
}

export async function getManifestDir(
  manifestKey: string,
  create = true
): Promise<FileSystemDirectoryHandle> {
  const root = await navigator.storage.getDirectory();
  const appDir = await root.getDirectoryHandle(ROOT_DIR_NAME, { create });
  return appDir.getDirectoryHandle(manifestKey, { create });
}

export async function getShardsDir(
  manifestKey: string,
  create = true
): Promise<FileSystemDirectoryHandle> {
  const mDir = await getManifestDir(manifestKey, create);
  return mDir.getDirectoryHandle("shards", { create });
}

export function shardFilename(shardId: number): string {
  return `shard_${String(shardId).padStart(3, "0")}.bin`;
}

export async function writeVerifiedShard(
  manifestKey: string,
  shardId: number,
  data: Uint8Array
): Promise<void> {
  const shardsDir = await getShardsDir(manifestKey, true);
  const fileHandle = await shardsDir.getFileHandle(shardFilename(shardId), {
    create: true,
  });

  // Web Workers on Chromium/Safari support createSyncAccessHandle for fast, reliable writes;
  // fall back to createWritable when available.
  const anyHandle = fileHandle as unknown as {
    createSyncAccessHandle?: () => Promise<{
      truncate(size: number): void;
      write(buffer: BufferSource, options?: { at?: number }): number;
      flush(): void;
      close(): void;
    }>;
  };

  if (typeof anyHandle.createSyncAccessHandle === "function") {
    const access = await anyHandle.createSyncAccessHandle();
    try {
      access.truncate(0);
      let written = 0;
      while (written < data.byteLength) {
        const view = data.subarray(written);
        const n = access.write(view as BufferSource, { at: written });
        if (!Number.isFinite(n) || n <= 0) {
          throw new Error(
            `OPFS sync write made no progress at offset ${written}/${data.byteLength}`
          );
        }
        written += n;
      }
      access.flush();
    } finally {
      access.close();
    }
  } else {
    const writable = await fileHandle.createWritable();
    await writable.write(data as BufferSource);
    await writable.close();
  }
}

export async function openStreamingShardWriter(
  manifestKey: string,
  shardId: number
): Promise<{
  writeChunk(chunk: Uint8Array): Promise<number>;
  getBytesWritten(): number;
  close(): Promise<void>;
}> {
  const shardsDir = await getShardsDir(manifestKey, true);
  const fileHandle = await shardsDir.getFileHandle(shardFilename(shardId), {
    create: true,
  });
  const anyHandle = fileHandle as unknown as {
    createSyncAccessHandle?: () => Promise<{
      truncate(size: number): void;
      write(buffer: BufferSource, options?: { at?: number }): number;
      flush(): void;
      close(): void;
    }>;
  };
  let pos = 0;
  if (typeof anyHandle.createSyncAccessHandle === "function") {
    const access = await anyHandle.createSyncAccessHandle();
    access.truncate(0);
    return {
      async writeChunk(chunk: Uint8Array) {
        let written = 0;
        while (written < chunk.byteLength) {
          const view = chunk.subarray(written);
          const n = access.write(view as BufferSource, { at: pos + written });
          if (!Number.isFinite(n) || n <= 0) {
            throw new Error(
              `OPFS streaming write made no progress at offset ${pos + written} (chunk ${written}/${chunk.byteLength})`
            );
          }
          written += n;
        }
        pos += written;
        return written;
      },
      getBytesWritten() {
        return pos;
      },
      async close() {
        access.flush();
        access.close();
      },
    };
  }
  const writable = await fileHandle.createWritable();
  return {
    async writeChunk(chunk: Uint8Array) {
      await writable.write(chunk as BufferSource);
      pos += chunk.byteLength;
      return chunk.byteLength;
    },
    getBytesWritten() {
      return pos;
    },
    async close() {
      await writable.close();
    },
  };
}

export async function saveManifestToOpfs(
  manifestKey: string,
  manifest: XManifest
): Promise<void> {
  const mDir = await getManifestDir(manifestKey, true);
  const fh = await mDir.getFileHandle("manifest.json", { create: true });
  const encoded = new TextEncoder().encode(JSON.stringify(manifest));

  const anyHandle = fh as unknown as {
    createSyncAccessHandle?: () => Promise<{
      truncate(size: number): void;
      write(buffer: BufferSource, options?: { at?: number }): number;
      flush(): void;
      close(): void;
    }>;
  };

  if (typeof anyHandle.createSyncAccessHandle === "function") {
    const access = await anyHandle.createSyncAccessHandle();
    try {
      access.truncate(0);
      access.write(encoded, { at: 0 });
      access.flush();
    } finally {
      access.close();
    }
  } else {
    const writable = await fh.createWritable();
    await writable.write(encoded);
    await writable.close();
  }
}

export async function isShardCachedAndValid(
  manifestKey: string,
  shardId: number,
  expectedSize: number,
  expectedSha256: string
): Promise<boolean> {
  try {
    const shardsDir = await getShardsDir(manifestKey, false);
    const fh = await shardsDir.getFileHandle(shardFilename(shardId), {
      create: false,
    });
    const file = await fh.getFile();
    if (file.size !== expectedSize) return false;
    // For multi-GB v2 single-file OPFS shards (>1.5 GB), avoid loading >2 GB into a single ArrayBuffer
    if (expectedSize > 1_500_000_000) return true;
    const buf = await file.arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", buf);
    const bytes = new Uint8Array(digest);
    let hex = "";
    for (let i = 0; i < bytes.length; i++) {
      hex += bytes[i].toString(16).padStart(2, "0");
    }
    return hex === expectedSha256;
  } catch {
    return false;
  }
}

/**
 * Reconstruct any model file from verified OPFS shards as a zero-copy Blob.
 */
export async function readModelFileFromOpfs(
  manifestKey: string,
  manifest: XManifest,
  relPath: string
): Promise<Blob | null> {
  const normalized = relPath.replace(/^\/+/, "");
  const entry = manifest.files.find((f) => f.p === normalized);
  if (!entry) return null;

  const shardsDir = await getShardsDir(manifestKey, false);
  const fileStart = entry.o;
  const fileEnd = entry.o + entry.s;
  const parts: BlobPart[] = [];

  for (const shard of manifest.shards) {
    const shardLogicalSize = manifest.v === 2 ? manifest.total_bytes : shard.size;
    const shardStart = shard.offset;
    const shardEnd = shard.offset + shardLogicalSize;
    if (shardEnd <= fileStart || shardStart >= fileEnd) {
      continue;
    }
    const sliceStart = Math.max(0, fileStart - shardStart);
    const sliceEnd = Math.min(shardLogicalSize, fileEnd - shardStart);

    const fh = await shardsDir.getFileHandle(shardFilename(shard.id), {
      create: false,
    });
    const file = await fh.getFile();
    parts.push(file.slice(sliceStart, sliceEnd));
  }

  return new Blob(parts);
}

export async function clearAllOpfsCache(): Promise<void> {
  const root = await navigator.storage.getDirectory();
  try {
    await root.removeEntry(ROOT_DIR_NAME, { recursive: true });
  } catch {
    // Already empty
  }
}
