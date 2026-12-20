/**
 * WebGPU Compute Shader Luma Block Extractor (Zero-Copy VideoFrame -> GPUExternalTexture)
 *
 * Replaces CPU VideoFrame.copyTo() (~3.1 MB/frame PCIe readback + JS pixel loops) with:
 *   Pass 1: 32,400 GPU threads sample the 2x2 inner core of every BxB Luma block
 *           directly from GPUExternalTexture (imported zero-copy from hardware VideoDecoder).
 *   Pass 2: Single-workgroup GPU reduction computes adaptive checkerboard border threshold.
 *   Pass 3: 989 GPU threads pack all 3,956 inner frame bytes MSB-first into u32 words.
 *   Readback: Only 4 KB per frame copied from GPU -> Worker (~785x less PCIe traffic!).
 */

import { getGeometry, type FrameGeometry } from "./protocol";

// WebGPU minimal type declarations for Web Worker context
interface GpuLikeAdapter {
  requestDevice(): Promise<GpuLikeDevice>;
}
interface GpuLikeDevice {
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: unknown): unknown;
  createBuffer(desc: { size: number; usage: number }): GpuLikeBuffer;
  createBindGroup(desc: unknown): unknown;
  importExternalTexture(desc: { source: VideoFrame }): unknown;
  createCommandEncoder(): {
    beginComputePass(): {
      setPipeline(p: unknown): void;
      setBindGroup(idx: number, bg: unknown): void;
      dispatchWorkgroups(x: number, y?: number, z?: number): void;
      end(): void;
    };
    copyBufferToBuffer(
      src: GpuLikeBuffer,
      srcOff: number,
      dst: GpuLikeBuffer,
      dstOff: number,
      size: number
    ): void;
    finish(): unknown;
  };
  queue: {
    submit(cmds: unknown[]): void;
  };
  destroy(): void;
}
interface GpuLikeBuffer {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  STORAGE: 0x0080,
};
const GPU_MAP_READ = 0x0001;

function buildSampleShader(geo: FrameGeometry): string {
  const b = geo.blockSize;
  const c0 = (b >> 1) - 1;
  const c1 = c0 + 1;
  return /* wgsl */ `
@group(0) @binding(0) var extTex: texture_external;
@group(0) @binding(1) var<storage, read_write> blockLuma: array<f32>;

const COLS: u32 = ${geo.cols}u;
const ROWS: u32 = ${geo.rows}u;
const B: i32 = ${b};
const C0: i32 = ${c0};
const C1: i32 = ${c1};

fn lumaOf(p: vec4<f32>) -> f32 {
  return dot(p.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let r = gid.y;
  if (c >= COLS || r >= ROWS) {
    return;
  }
  let bx = i32(c) * B;
  let by = i32(r) * B;
  let s0 = lumaOf(textureLoad(extTex, vec2<i32>(bx + C0, by + C0)));
  let s1 = lumaOf(textureLoad(extTex, vec2<i32>(bx + C1, by + C0)));
  let s2 = lumaOf(textureLoad(extTex, vec2<i32>(bx + C0, by + C1)));
  let s3 = lumaOf(textureLoad(extTex, vec2<i32>(bx + C1, by + C1)));
  blockLuma[r * COLS + c] = (s0 + s1 + s2 + s3) * 0.25;
}
`;
}

function buildThresholdAndPackShader(geo: FrameGeometry): string {
  const totalBytes = geo.totalInnerBytes;
  const totalWords = Math.ceil(totalBytes / 4);
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> blockLuma: array<f32>;
@group(0) @binding(1) var<storage, read_write> params: array<f32>; // [0]=threshold, [1]=contrast
@group(0) @binding(2) var<storage, read_write> packedWords: array<u32>;

const COLS: u32 = ${geo.cols}u;
const ROWS: u32 = ${geo.rows}u;
const INNER_COLS: u32 = ${geo.innerCols}u;
const INNER_ROWS: u32 = ${geo.innerRows}u;
const TOTAL_BYTES: u32 = ${totalBytes}u;
const TOTAL_WORDS: u32 = ${totalWords}u;

@compute @workgroup_size(1)
fn calcThreshold() {
  var sumBlack: f32 = 0.0;
  var cntBlack: f32 = 0.0;
  var sumWhite: f32 = 0.0;
  var cntWhite: f32 = 0.0;

  // Top & bottom rows
  for (var c: u32 = 0u; c < COLS; c = c + 1u) {
    let topV = blockLuma[c];
    if ((c & 1u) == 0u) { sumBlack += topV; cntBlack += 1.0; } else { sumWhite += topV; cntWhite += 1.0; }

    let botR = ROWS - 1u;
    let botV = blockLuma[botR * COLS + c];
    if (((botR + c) & 1u) == 0u) { sumBlack += botV; cntBlack += 1.0; } else { sumWhite += botV; cntWhite += 1.0; }
  }

  // Left & right interior columns
  for (var r: u32 = 1u; r < ROWS - 1u; r = r + 1u) {
    let leftV = blockLuma[r * COLS];
    if ((r & 1u) == 0u) { sumBlack += leftV; cntBlack += 1.0; } else { sumWhite += leftV; cntWhite += 1.0; }

    let rightC = COLS - 1u;
    let rightV = blockLuma[r * COLS + rightC];
    if (((r + rightC) & 1u) == 0u) { sumBlack += rightV; cntBlack += 1.0; } else { sumWhite += rightV; cntWhite += 1.0; }
  }

  let meanB = sumBlack / max(1.0, cntBlack);
  let meanW = sumWhite / max(1.0, cntWhite);
  params[0] = 0.5 * (meanB + meanW);
  params[1] = meanW - meanB;
}

@compute @workgroup_size(64)
fn packBits(@builtin(global_invocation_id) gid: vec3<u32>) {
  let wordIdx = gid.x;
  if (wordIdx >= TOTAL_WORDS) {
    return;
  }
  let thresh = params[0];
  let contrast = params[1];
  if (contrast < 0.15) {
    packedWords[wordIdx] = 0u;
    return;
  }

  // Pack 4 bytes (little-endian into u32 so Uint8Array view has exact byte order)
  var wordVal: u32 = 0u;
  for (var bIdx: u32 = 0u; bIdx < 4u; bIdx = bIdx + 1u) {
    let byteOffset = wordIdx * 4u + bIdx;
    if (byteOffset >= TOTAL_BYTES) {
      break;
    }
    var byteVal: u32 = 0u;
    let bitBase = byteOffset * 8u;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
      let linearBit = bitBase + k;
      let ir = linearBit / INNER_COLS;
      let ic = linearBit - ir * INNER_COLS;
      let v = blockLuma[(ir + 1u) * COLS + (ic + 1u)];
      let bit = select(0u, 1u, v >= thresh);
      byteVal = (byteVal << 1u) | bit;
    }
    wordVal = wordVal | (byteVal << (bIdx * 8u));
  }
  packedWords[wordIdx] = wordVal;
}
`;
}

export class WebGpuFrameExtractor {
  public readonly geo: FrameGeometry;
  private readonly device: GpuLikeDevice;
  private readonly samplePipeline: unknown;
  private readonly thresholdPipeline: unknown;
  private readonly packPipeline: unknown;
  private readonly blockLumaBuf: GpuLikeBuffer;
  private readonly paramsBuf: GpuLikeBuffer;
  private readonly packedBuf: GpuLikeBuffer;
  private readonly readbackBuf: GpuLikeBuffer;
  private readonly thresholdBindGroup: unknown;
  private readonly packBindGroup: unknown;
  private readonly readbackBytes: number;
  private readonly workgroupsX: number;
  private readonly workgroupsY: number;
  private readonly packWorkgroups: number;

  private constructor(
    geo: FrameGeometry,
    device: GpuLikeDevice,
    samplePipeline: unknown,
    thresholdPipeline: unknown,
    packPipeline: unknown,
    blockLumaBuf: GpuLikeBuffer,
    paramsBuf: GpuLikeBuffer,
    packedBuf: GpuLikeBuffer,
    readbackBuf: GpuLikeBuffer,
    thresholdBindGroup: unknown,
    packBindGroup: unknown,
    readbackBytes: number
  ) {
    this.geo = geo;
    this.device = device;
    this.samplePipeline = samplePipeline;
    this.thresholdPipeline = thresholdPipeline;
    this.packPipeline = packPipeline;
    this.blockLumaBuf = blockLumaBuf;
    this.paramsBuf = paramsBuf;
    this.packedBuf = packedBuf;
    this.readbackBuf = readbackBuf;
    this.thresholdBindGroup = thresholdBindGroup;
    this.packBindGroup = packBindGroup;
    this.readbackBytes = readbackBytes;
    this.workgroupsX = Math.ceil(geo.cols / 16);
    this.workgroupsY = Math.ceil(geo.rows / 16);
    this.packWorkgroups = Math.ceil(Math.ceil(geo.totalInnerBytes / 4) / 64);
  }

  public static async create(
    blockSize = 8,
    rsNsym = 51
  ): Promise<WebGpuFrameExtractor | null> {
    const nav = self.navigator as Navigator & {
      gpu?: { requestAdapter: (opts?: unknown) => Promise<GpuLikeAdapter | null> };
    };
    if (!nav?.gpu) return null;

    try {
      const adapter = await nav.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      if (!adapter) return null;
      const device = await adapter.requestDevice();
      const geo = getGeometry(blockSize, rsNsym);

      const sampleModule = device.createShaderModule({
        code: buildSampleShader(geo),
      });
      const packModule = device.createShaderModule({
        code: buildThresholdAndPackShader(geo),
      });

      const samplePipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module: sampleModule, entryPoint: "main" },
      });
      const thresholdPipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module: packModule, entryPoint: "calcThreshold" },
      });
      const packPipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module: packModule, entryPoint: "packBits" },
      });

      const blockLumaBuf = device.createBuffer({
        size: geo.rows * geo.cols * 4,
        usage: GPU_BUFFER_USAGE.STORAGE,
      });
      const paramsBuf = device.createBuffer({
        size: 16,
        usage: GPU_BUFFER_USAGE.STORAGE,
      });

      const totalWords = Math.ceil(geo.totalInnerBytes / 4);
      const readbackBytes = totalWords * 4;

      const packedBuf = device.createBuffer({
        size: readbackBytes,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
      });
      const readbackBuf = device.createBuffer({
        size: readbackBytes,
        usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
      });

      const tAny = thresholdPipeline as { getBindGroupLayout(i: number): unknown };
      const thresholdBindGroup = device.createBindGroup({
        layout: tAny.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: blockLumaBuf } },
          { binding: 1, resource: { buffer: paramsBuf } },
        ],
      });

      const pAny = packPipeline as { getBindGroupLayout(i: number): unknown };
      const packBindGroup = device.createBindGroup({
        layout: pAny.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: blockLumaBuf } },
          { binding: 1, resource: { buffer: paramsBuf } },
          { binding: 2, resource: { buffer: packedBuf } },
        ],
      });

      return new WebGpuFrameExtractor(
        geo,
        device,
        samplePipeline,
        thresholdPipeline,
        packPipeline,
        blockLumaBuf,
        paramsBuf,
        packedBuf,
        readbackBuf,
        thresholdBindGroup,
        packBindGroup,
        readbackBytes
      );
    } catch {
      return null;
    }
  }

  /**
   * Extract all 3,956 inner frame bytes directly on the GPU from a VideoFrame.
   */
  public async extractFrameBytes(frame: VideoFrame): Promise<Uint8Array> {
    const extTex = this.device.importExternalTexture({ source: frame });
    const spAny = this.samplePipeline as { getBindGroupLayout(i: number): unknown };
    const sampleBindGroup = this.device.createBindGroup({
      layout: spAny.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: extTex },
        { binding: 1, resource: { buffer: this.blockLumaBuf } },
      ],
    });

    const encoder = this.device.createCommandEncoder();

    const pass1 = encoder.beginComputePass();
    pass1.setPipeline(this.samplePipeline);
    pass1.setBindGroup(0, sampleBindGroup);
    pass1.dispatchWorkgroups(this.workgroupsX, this.workgroupsY, 1);
    pass1.end();

    const pass2 = encoder.beginComputePass();
    pass2.setPipeline(this.thresholdPipeline);
    pass2.setBindGroup(0, this.thresholdBindGroup);
    pass2.dispatchWorkgroups(1, 1, 1);
    pass2.end();

    const pass3 = encoder.beginComputePass();
    pass3.setPipeline(this.packPipeline);
    pass3.setBindGroup(0, this.packBindGroup);
    pass3.dispatchWorkgroups(this.packWorkgroups, 1, 1);
    pass3.end();

    encoder.copyBufferToBuffer(
      this.packedBuf,
      0,
      this.readbackBuf,
      0,
      this.readbackBytes
    );
    this.device.queue.submit([encoder.finish()]);

    await this.readbackBuf.mapAsync(GPU_MAP_READ);
    const mapped = this.readbackBuf.getMappedRange(0, this.geo.totalInnerBytes);
    const out = new Uint8Array(this.geo.totalInnerBytes);
    out.set(new Uint8Array(mapped));
    this.readbackBuf.unmap();
    return out;
  }

  public destroy(): void {
    this.blockLumaBuf.destroy();
    this.paramsBuf.destroy();
    this.packedBuf.destroy();
    this.readbackBuf.destroy();
    this.device.destroy();
  }
}
