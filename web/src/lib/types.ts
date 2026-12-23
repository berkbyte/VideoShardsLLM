export interface ManifestCodec {
  w: number;
  h: number;
  b: number; // block size (8 or 12 for v1, 4 for v2-4K)
  rs: number; // RS parity bytes per 255-byte codeword
  fps: number;
  rep?: number;
  // v2-4K optional fields
  m?: number; // PAM-M levels (8)
  warmup?: number;
  sb_frames?: number;
  ldpc_nb?: number;
  ldpc_kb?: number;
  ldpc_z?: number;
  stride?: number;
  vs2z_block?: number;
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
  preview_url?: string;
  superblocks?: number;
  duration_min?: number;
}

export interface XManifest {
  v: number;
  profile: string;
  model_id: string;
  dtype: string;
  total_bytes: number;
  vs2z_bytes?: number;
  vs2z_sha256?: string;
  codec: ManifestCodec;
  files: ManifestFileEntry[];
  shards: ManifestShardEntry[];
}

export interface PerfWindowEvent {
  ts: number; // performance.timeOrigin + performance.now()
  event: string;
  visibilityState: string;
  hasFocus: boolean;
}

export interface PerfExperiments {
  videoMode: "auto" | "hw" | "sw";
  uiMode: "normal" | "noanim" | "minimal";
  optimizeForLatency: boolean;
  localTest?: boolean;
}

export interface PerfSbRecord {
  runId: string;
  sbIdx: number;
  startAt: number;
  doneAt: number;
  sbFrames: number;
  completedFrames: number;
  bytesWritten: number;
  writerQueueDepth: number;
  adapter: string;
  requestedVideoMode: "hw" | "sw";
  experiments: PerfExperiments;
  error: string | null;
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
  ldpcReadbackMs: number;
  rsCpuMs: number;
  rsRepairedCount: number;
  inflateMs: number;
  unshuffleMs: number;
  copyMs: number;
  opfsWriteMs: number;
  visAtStart: string;
  focusAtStart: boolean;
  visAtDone: string;
  focusAtDone: boolean;
  crossedStateChange: boolean;
  cardFpsReported: number;
  modeSwitchReason?: string;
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
  decodeGpuLabel?: string;
  timingNote?: string;
  bytesWritten?: number;
  completedFrames?: number;
  perfRecord?: PerfSbRecord;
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

export interface ChatAttachment {
  id: string;
  kind: "image" | "audio" | "text";
  name: string;
  mimeType: string;
  size: number;
  /** Data URL for image/audio preview & download, or RawImage loading */
  dataUrl?: string;
  /** 16kHz mono PCM Float32Array for audio attachments */
  audioPcm?: Float32Array;
  /** Text content for .txt / .md / code files */
  textContent?: string;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
  attachments?: ChatAttachment[];
}
