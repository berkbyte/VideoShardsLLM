export interface ManifestCodec {
  w: number;
  h: number;
  b: number; // block size (8 or 12)
  rs: number; // RS parity bytes per 255-byte codeword (default 51)
  fps: number;
  rep: number;
}

export interface ManifestFileEntry {
  p: string; // relative path e.g. "onnx/model_q4f16.onnx"
  o: number; // byte offset in concatenated stream
  s: number; // byte size
  h: string; // sha256 hex
}

export interface ManifestShardEntry {
  id: number;
  offset: number;
  size: number;
  sha256: string;
  frames: number;
  video: string;
  url: string;
}

export interface XManifest {
  v: number;
  profile: string;
  model_id: string;
  dtype: string;
  total_bytes: number;
  codec: ManifestCodec;
  files: ManifestFileEntry[];
  shards: ManifestShardEntry[];
}

export interface DecoderProgressEvent {
  type: "progress";
  shardIndex: number;
  totalShards: number;
  shardId: number;
  status: "cached" | "fetching" | "decoding" | "verifying" | "done";
  framesDecoded: number;
  totalFrames: number;
  fps: number;
  rsCorrectedBytes: number;
  verifiedShards: number;
  cachedShards: number;
  lastShardSha256?: string;
  decodeBackend?: "webgpu" | "cpu";
}

export interface DecoderCompleteEvent {
  type: "complete";
  manifestKey: string;
  instantBoot: boolean;
  totalRsCorrectedBytes: number;
  totalDurationMs: number;
  verifiedShards: number;
}

export interface DecoderErrorEvent {
  type: "error";
  message: string;
}

export type DecoderWorkerOutMessage =
  | DecoderProgressEvent
  | DecoderCompleteEvent
  | DecoderErrorEvent;

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}
