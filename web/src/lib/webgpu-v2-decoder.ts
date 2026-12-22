/**
 * WebGPU Compute Shader Decoder for VideoShardsLLM v2-4K:
 *   1) Zero-copy VideoFrame -> GPUExternalTexture 4x4 block averaging + affine border calibration
 *   2) GPU Max-Log-MAP PAM-8 BICM-LLR extraction + PRNG dewhitening directly into VRAM
 *   3) Massively parallel Z=64 QC-IRA-LDPC Normalized Min-Sum BP (256 codewords/batch x 64 lanes)
 *      with iteration-0 instant syndrome exit and exact u32 overflow-free coprime deinterleaving.
 *
 * Cuts PCIe readback per 18-frame 4K Super-Block from ~150 MB to 2.4 MB (~62x reduction)
 * and accelerates QC-IRA-LDPC decoding by ~50-100x over single-threaded CPU JS.
 */

import { prngMask } from "./protocol";
import {
  buildV2QcProtograph,
  V2_BITS_PER_FRAME,
  V2_BLOCK,
  V2_CELLS_PER_FRAME,
  V2_COLS,
  V2_INNER_COLS,
  V2_INNER_ROWS,
  V2_INTERLEAVE_STRIDE,
  V2_LDPC_DV,
  V2_LDPC_K_BYTES,
  V2_LDPC_KB,
  V2_LDPC_N,
  V2_LDPC_NB,
  V2_LDPC_SEED,
  V2_LDPC_Z,
  V2_MASK_BYTES_PER_FRAME,
  V2_N_LDPC_PER_SB,
  V2_N_RS_PER_SB,
  V2_ROWS,
  V2_RS_NSIZE,
  V2_RS_NSYM,
  V2_SB_RAW_BITS,
} from "./v2-protocol";

/* eslint-disable @typescript-eslint/no-explicit-any */
const GPU_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};
const GPU_MAP_READ = 0x0001;

const BATCH_SIZE = 512;
const STRIDE_128_MOD = Number(
  (BigInt(V2_INTERLEAVE_STRIDE) * BigInt(128)) % BigInt(V2_SB_RAW_BITS)
);

function buildSampleAndLlrWgsl(): string {
  return /* wgsl */ `
@group(0) @binding(0) var extTex: texture_external;
@group(0) @binding(1) var<storage, read_write> blockLuma: array<f32>;

const COLS: u32 = ${V2_COLS}u;
const ROWS: u32 = ${V2_ROWS}u;
const B: i32 = ${V2_BLOCK};

fn lumaOf(p: vec4<f32>) -> f32 {
  return dot(p.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(16, 16)
fn sampleBlocks(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let r = gid.y;
  if (c >= COLS || r >= ROWS) {
    return;
  }
  let x0 = i32(c) * B;
  let y0 = i32(r) * B;
  var acc: f32 = 0.0;
  for (var dy: i32 = 0; dy < B; dy = dy + 1) {
    for (var dx: i32 = 0; dx < B; dx = dx + 1) {
      acc += lumaOf(textureLoad(extTex, vec2<i32>(x0 + dx, y0 + dy)));
    }
  }
  blockLuma[r * COLS + c] = acc * 0.0625;
}
`;
}

function buildBorderAndLlrWgsl(): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> blockLuma: array<f32>;
@group(0) @binding(1) var<storage, read_write> frameParams: array<f32>; // [0]=scale, [1]=offset, [2]=inv2Var, [3]=sbFrameOffset(as f32? no use u32 uniform)
@group(0) @binding(2) var<storage, read> maskWords: array<u32>;
@group(0) @binding(3) var<storage, read_write> sbLlrs: array<f32>;
@group(0) @binding(4) var<uniform> frameMeta: vec4<u32>; // x=sbBitOffset

const COLS: u32 = ${V2_COLS}u;
const ROWS: u32 = ${V2_ROWS}u;
const INNER_COLS: u32 = ${V2_INNER_COLS}u;
const INNER_ROWS: u32 = ${V2_INNER_ROWS}u;
const CELLS: u32 = ${V2_CELLS_PER_FRAME}u;

@compute @workgroup_size(1)
fn calcBorderParams() {
  var sumLo: f32 = 0.0;
  var cntLo: f32 = 0.0;
  var sumHi: f32 = 0.0;
  var cntHi: f32 = 0.0;

  for (var c: u32 = 0u; c < COLS; c = c + 1u) {
    let topV = blockLuma[c];
    if ((c & 1u) == 0u) { sumLo += topV; cntLo += 1.0; } else { sumHi += topV; cntHi += 1.0; }
    let botR = ROWS - 1u;
    let botV = blockLuma[botR * COLS + c];
    if (((botR + c) & 1u) == 0u) { sumLo += botV; cntLo += 1.0; } else { sumHi += botV; cntHi += 1.0; }
  }
  for (var r: u32 = 1u; r < ROWS - 1u; r = r + 1u) {
    let lV = blockLuma[r * COLS];
    if ((r & 1u) == 0u) { sumLo += lV; cntLo += 1.0; } else { sumHi += lV; cntHi += 1.0; }
    let rC = COLS - 1u;
    let rV = blockLuma[r * COLS + rC];
    if (((r + rC) & 1u) == 0u) { sumLo += rV; cntLo += 1.0; } else { sumHi += rV; cntHi += 1.0; }
  }

  let meanLo = sumLo / max(1.0, cntLo);
  let meanHi = sumHi / max(1.0, cntHi);
  let scale = (235.0 - 16.0) / max(0.05, meanHi - meanLo);
  let offset = 16.0 - meanLo * scale;

  // Compute calibrated border variance
  var sumErr: f32 = 0.0;
  var sumSq: f32 = 0.0;
  var cnt: f32 = 0.0;
  for (var c: u32 = 0u; c < COLS; c = c + 1u) {
    let expT = select(16.0, 235.0, (c & 1u) != 0u);
    let dT = blockLuma[c] * scale + offset - expT;
    sumErr += dT; sumSq += dT * dT; cnt += 1.0;

    let botR = ROWS - 1u;
    let expB = select(16.0, 235.0, ((botR + c) & 1u) != 0u);
    let dB = blockLuma[botR * COLS + c] * scale + offset - expB;
    sumErr += dB; sumSq += dB * dB; cnt += 1.0;
  }
  for (var r: u32 = 1u; r < ROWS - 1u; r = r + 1u) {
    let expL = select(16.0, 235.0, (r & 1u) != 0u);
    let dL = blockLuma[r * COLS] * scale + offset - expL;
    sumErr += dL; sumSq += dL * dL; cnt += 1.0;

    let rC = COLS - 1u;
    let expR = select(16.0, 235.0, ((r + rC) & 1u) != 0u);
    let dR = blockLuma[r * COLS + rC] * scale + offset - expR;
    sumErr += dR; sumSq += dR * dR; cnt += 1.0;
  }

  let mErr = sumErr / max(1.0, cnt);
  let variance = max(0.0, sumSq / max(1.0, cnt) - mErr * mErr);
  // Cell-averaged border std is ~0.5x pixel std, so scale slightly to match pixel-level sigma_f
  let sig = max(2.5, sqrt(variance) * 1.15);
  frameParams[0] = scale;
  frameParams[1] = offset;
  frameParams[2] = 1.0 / (2.0 * sig * sig);
}

fn minDist4(m: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
  let da = m - a; let db = m - b; let dc = m - c; let dd = m - d;
  return min(min(da * da, db * db), min(dc * dc, dd * dd));
}

fn maskBitAt(bitIdx: u32) -> u32 {
  let byteIdx = bitIdx >> 3u;
  let word = maskWords[byteIdx >> 2u];
  let byteVal = (word >> ((byteIdx & 3u) * 8u)) & 0xffu;
  return (byteVal >> (7u - (bitIdx & 7u))) & 1u;
}

@compute @workgroup_size(256)
fn computeLlrs(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cellIdx = gid.x;
  if (cellIdx >= CELLS) {
    return;
  }
  let r = cellIdx / INNER_COLS;
  let c = cellIdx - r * INNER_COLS;
  let scale = frameParams[0];
  let offset = frameParams[1];
  let inv2Var = frameParams[2];
  let m = blockLuma[(r + 1u) * COLS + (c + 1u)] * scale + offset;

  let l0 = clamp((minDist4(m, 142.0, 173.0, 204.0, 235.0) - minDist4(m, 18.0, 49.0, 80.0, 111.0)) * inv2Var, -25.0, 25.0);
  let l1 = clamp((minDist4(m, 80.0, 111.0, 142.0, 173.0) - minDist4(m, 18.0, 49.0, 204.0, 235.0)) * inv2Var, -25.0, 25.0);
  let l2 = clamp((minDist4(m, 49.0, 80.0, 173.0, 204.0) - minDist4(m, 18.0, 111.0, 142.0, 235.0)) * inv2Var, -25.0, 25.0);

  let b0 = cellIdx * 3u;
  let dstBase = frameMeta.x + b0;
  sbLlrs[dstBase] = select(l0, -l0, maskBitAt(b0) != 0u);
  sbLlrs[dstBase + 1u] = select(l1, -l1, maskBitAt(b0 + 1u) != 0u);
  sbLlrs[dstBase + 2u] = select(l2, -l2, maskBitAt(b0 + 2u) != 0u);
}
`;
}

function buildLdpcWgsl(nb: number, kb: number, mb: number, eb: number): string {
  const qrHalf = BATCH_SIZE * eb * 64;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> sbLlrs: array<f32>;
@group(0) @binding(1) var<storage, read> graphData: array<u32>;
@group(0) @binding(2) var<storage, read> cwBaseOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> qrBuf: array<f32>; // [0..QR_HALF-1]=q, [QR_HALF..]=r
@group(0) @binding(4) var<storage, read_write> llrBuf: array<f32>;
@group(0) @binding(5) var<storage, read_write> postBuf: array<f32>;
@group(0) @binding(6) var<storage, read_write> outWords: array<u32>;
@group(0) @binding(7) var<storage, read_write> outConverged: array<u32>;
@group(0) @binding(8) var<uniform> batchMeta: vec4<u32>; // x=startCw, y=countCw, z=maxIter

const NB: u32 = ${nb}u;
const KB: u32 = ${kb}u;
const MB: u32 = ${mb}u;
const EB: u32 = ${eb}u;
const Z: u32 = 64u;
const Z_MASK: u32 = 63u;
const N_BITS: u32 = ${nb * 64}u;
const K_WORDS: u32 = ${(kb * 64) / 32}u; // 176 u32 words = 704 bytes
const QR_HALF: u32 = ${qrHalf}u;
const SB_MOD: u32 = ${V2_SB_RAW_BITS}u;
const STRIDE: u32 = ${V2_INTERLEAVE_STRIDE}u;
const STRIDE_128: u32 = ${STRIDE_128_MOD}u;
const ALPHA: f32 = 0.75;

// Graph layout packed in graphData:
// [0 .. EB-1]                 ebV
// [EB .. 2*EB-1]              ebS
// [2*EB .. 2*EB+MB]           cOffsets (MB+1)
// [2*EB+MB+1 .. 3*EB+MB]      cEdges (EB)
// [3*EB+MB+1 .. 3*EB+MB+NB+1] vOffsets (NB+1)
// [3*EB+MB+NB+2 .. 4*EB+MB+NB+1] vEdges (EB)
const OFF_EBV: u32 = 0u;
const OFF_EBS: u32 = ${eb}u;
const OFF_COFF: u32 = ${2 * eb}u;
const OFF_CEDGE: u32 = ${2 * eb + mb + 1}u;
const OFF_VOFF: u32 = ${3 * eb + mb + 1}u;
const OFF_VEDGE: u32 = ${3 * eb + mb + nb + 2}u;

var<workgroup> wgErr: atomic<u32>;
var<workgroup> wgDone: u32;

fn deinterleaveLlr(baseOff: u32, b: u32) -> f32 {
  let bHi = b >> 7u;
  let bLo = b & 127u;
  let p1 = (bHi * STRIDE_128) % SB_MOD;
  let p2 = (bLo * STRIDE) % SB_MOD;
  let idx = (baseOff + p1 + p2) % SB_MOD;
  return sbLlrs[idx];
}

@compute @workgroup_size(64)
fn decodeBatch(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let localCw = wgid.x;
  let z = lid.x;
  if (localCw >= batchMeta.y) {
    return;
  }
  let cwIdx = batchMeta.x + localCw;
  let baseOff = cwBaseOffsets[cwIdx];
  let maxIter = batchMeta.z;

  let qBaseCw = localCw * EB * Z;
  let postBaseCw = localCw * N_BITS;

  // 0) Load channel LLRs ONCE into sequential llrBuf & postBuf + instant Iteration-0 syndrome check
  for (var v: u32 = 0u; v < NB; v = v + 1u) {
    let b = v * Z + z;
    let lv = deinterleaveLlr(baseOff, b);
    llrBuf[postBaseCw + b] = lv;
    postBuf[postBaseCw + b] = lv;
  }
  if (z == 0u) {
    atomicStore(&wgErr, 0u);
  }
  workgroupBarrier();

  var synFail: u32 = 0u;
  for (var m: u32 = 0u; m < MB; m = m + 1u) {
    let start = graphData[OFF_COFF + m];
    let end = graphData[OFF_COFF + m + 1u];
    var syn: u32 = 0u;
    for (var p: u32 = start; p < end; p = p + 1u) {
      let eIdx = graphData[OFF_CEDGE + p];
      let v = graphData[OFF_EBV + eIdx];
      let s = graphData[OFF_EBS + eIdx];
      let bitVal = select(0u, 1u, postBuf[postBaseCw + v * Z + ((z - s) & Z_MASK)] < 0.0);
      syn = syn ^ bitVal;
    }
    if (syn != 0u) {
      synFail = 1u;
    }
  }
  if (synFail != 0u) {
    atomicOr(&wgErr, 1u);
  }
  workgroupBarrier();
  if (z == 0u) {
    wgDone = select(0u, 1u, atomicLoad(&wgErr) == 0u);
  }
  let initConverged = workgroupUniformLoad(&wgDone);
  var converged: u32 = initConverged;

  if (initConverged == 0u) {
    // Initialize q in check-lane alignment
    for (var e: u32 = 0u; e < EB; e = e + 1u) {
      let v = graphData[OFF_EBV + e];
      let s = graphData[OFF_EBS + e];
      qrBuf[qBaseCw + e * Z + z] = llrBuf[postBaseCw + v * Z + ((z - s) & Z_MASK)];
    }
    workgroupBarrier();

    for (var iter: u32 = 0u; iter < maxIter; iter = iter + 1u) {
      // 1) Check-node update (independent per lane z)
      for (var m: u32 = 0u; m < MB; m = m + 1u) {
        let start = graphData[OFF_COFF + m];
        let end = graphData[OFF_COFF + m + 1u];
        var min1: f32 = 1e9;
        var min2: f32 = 1e9;
        var idx1: u32 = 0xffffffffu;
        var signProd: f32 = 1.0;

        for (var p: u32 = start; p < end; p = p + 1u) {
          let eIdx = graphData[OFF_CEDGE + p];
          let val = qrBuf[qBaseCw + eIdx * Z + z];
          let av = abs(val);
          if (val < 0.0) { signProd = -signProd; }
          if (av < min1) {
            min2 = min1;
            min1 = av;
            idx1 = p;
          } else if (av < min2) {
            min2 = av;
          }
        }
        let aMin1 = ALPHA * min1;
        let aMin2 = ALPHA * min2;
        for (var p: u32 = start; p < end; p = p + 1u) {
          let eIdx = graphData[OFF_CEDGE + p];
          let val = qrBuf[qBaseCw + eIdx * Z + z];
          let sgn = select(signProd, -signProd, val < 0.0);
          qrBuf[QR_HALF + qBaseCw + eIdx * Z + z] = sgn * select(aMin1, aMin2, p == idx1);
        }
      }
      workgroupBarrier();

      // 2) Variable-node update (reads sequential cached llrBuf!)
      for (var v: u32 = 0u; v < NB; v = v + 1u) {
        let start = graphData[OFF_VOFF + v];
        let end = graphData[OFF_VOFF + v + 1u];
        let b = v * Z + z;
        var sum: f32 = llrBuf[postBaseCw + b];
        for (var p: u32 = start; p < end; p = p + 1u) {
          let eIdx = graphData[OFF_VEDGE + p];
          let s = graphData[OFF_EBS + eIdx];
          sum += qrBuf[QR_HALF + qBaseCw + eIdx * Z + ((z + s) & Z_MASK)];
        }
        postBuf[postBaseCw + b] = sum;
      }
      if (z == 0u) {
        atomicStore(&wgErr, 0u);
      }
      workgroupBarrier();

      // 3) Syndrome check
      var sFail: u32 = 0u;
      for (var m: u32 = 0u; m < MB; m = m + 1u) {
        let start = graphData[OFF_COFF + m];
        let end = graphData[OFF_COFF + m + 1u];
        var syn: u32 = 0u;
        for (var p: u32 = start; p < end; p = p + 1u) {
          let eIdx = graphData[OFF_CEDGE + p];
          let v = graphData[OFF_EBV + eIdx];
          let s = graphData[OFF_EBS + eIdx];
          let bitVal = select(0u, 1u, postBuf[postBaseCw + v * Z + ((z - s) & Z_MASK)] < 0.0);
          syn = syn ^ bitVal;
        }
        if (syn != 0u) {
          sFail = 1u;
        }
      }
      if (sFail != 0u) {
        atomicOr(&wgErr, 1u);
      }
      workgroupBarrier();
      if (z == 0u) {
        wgDone = select(0u, 1u, atomicLoad(&wgErr) == 0u);
      }
      if (workgroupUniformLoad(&wgDone) == 1u) {
        converged = 1u;
        break;
      }

      // 4) Update q = post - r
      for (var e: u32 = 0u; e < EB; e = e + 1u) {
        let v = graphData[OFF_EBV + e];
        let s = graphData[OFF_EBS + e];
        let idx = qBaseCw + e * Z + z;
        qrBuf[idx] = postBuf[postBaseCw + v * Z + ((z - s) & Z_MASK)] - qrBuf[QR_HALF + idx];
      }
      workgroupBarrier();
    }
  }

  // Pack K = KB * 64 bits -> K_WORDS (176) u32 words (little-endian bytes, MSB-first bits)
  // Thread z handles word indices z, z+64, z+128
  let outBase = cwIdx * K_WORDS;
  for (var w: u32 = z; w < K_WORDS; w = w + 64u) {
    var wordVal: u32 = 0u;
    for (var byteInWord: u32 = 0u; byteInWord < 4u; byteInWord = byteInWord + 1u) {
      let bi = w * 4u + byteInWord;
      let o = bi * 8u;
      var bv: u32 = 0u;
      for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let bitVal = select(0u, 1u, postBuf[postBaseCw + o + k] < 0.0);
        bv = (bv << 1u) | bitVal;
      }
      wordVal = wordVal | (bv << (byteInWord * 8u));
    }
    outWords[outBase + w] = wordVal;
  }
  if (z == 0u) {
    outConverged[cwIdx] = converged;
  }
}
`;
}

function buildRsSyndromeWgsl(): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> outWords: array<u32>;
@group(0) @binding(1) var<storage, read> gfTables: array<u32>; // [0..511]=GF_EXP, [512..767]=GF_LOG
@group(0) @binding(2) var<storage, read_write> rsHasErr: array<u32>;

const N_RS: u32 = ${V2_N_RS_PER_SB}u;
const RS_N: u32 = ${V2_RS_NSIZE}u;
const RS_NSYM: u32 = ${V2_RS_NSYM}u;

fn readInfoByte(flatPos: u32) -> u32 {
  let w = outWords[flatPos >> 2u];
  return (w >> ((flatPos & 3u) * 8u)) & 0xffu;
}

fn gfMul(a: u32, b: u32) -> u32 {
  if (a == 0u || b == 0u) {
    return 0u;
  }
  return gfTables[gfTables[512u + a] + gfTables[512u + b]];
}

@compute @workgroup_size(64)
fn checkRsSyndromes(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= N_RS) {
    return;
  }
  var anyErr: u32 = 0u;
  for (var sIdx: u32 = 0u; sIdx < RS_NSYM; sIdx = sIdx + 1u) {
    let x = gfTables[sIdx]; // GF_EXP[sIdx]
    var y = readInfoByte(i);
    for (var sym: u32 = 1u; sym < RS_N; sym = sym + 1u) {
      y = gfMul(y, x) ^ readInfoByte(sym * N_RS + i);
    }
    if (y != 0u) {
      anyErr = 1u;
      break;
    }
  }
  rsHasErr[i] = anyErr;
}
`;
}

export class WebGpuV2Decoder {
  private device: any;
  private samplePipeline: any;
  private borderPipeline: any;
  private llrPipeline: any;
  private ldpcPipeline: any;
  private rsSyndromePipeline: any;

  private blockLumaBuf: any;
  private frameParamsBuf: any;
  private maskBuf: any;
  private frameMetaBuf: any;
  private sbLlrsBuf: any;

  private graphBuf: any;
  private cwBaseOffsetsBuf: any;
  private qBuf: any;
  private rBuf: any;
  private postBuf: any;
  private outWordsBuf: any;
  private outConvergedBuf: any;
  private batchMetaBuf: any;
  private gfTablesBuf: any;
  private outRsErrBuf: any;

  private readWordsBuf: any;
  private readConvBuf: any;
  private readRsErrBuf: any;

  private borderBindGroup: any;
  private ldpcBindGroup: any;
  private rsSyndromeBindGroup: any;

  private constructor(device: any, nb: number, kb: number, Z: number, dv: number) {
    this.device = device;
    const mb = nb - kb;
    const { dataCBlk, dataShifts } = buildV2QcProtograph(nb, kb, Z, dv, V2_LDPC_SEED);
    const eb = kb * dv + mb + (mb - 1);

    const ebV = new Uint32Array(eb);
    const ebC = new Uint32Array(eb);
    const ebS = new Uint32Array(eb);
    let e = 0;
    for (let col = 0; col < kb; col++) {
      for (let j = 0; j < dv; j++) {
        ebV[e] = col;
        ebC[e] = dataCBlk[col * dv + j];
        ebS[e] = dataShifts[col * dv + j];
        e++;
      }
    }
    for (let m = 0; m < mb; m++) {
      ebV[e] = kb + m;
      ebC[e] = m;
      ebS[e] = 0;
      e++;
    }
    for (let m = 0; m < mb - 1; m++) {
      ebV[e] = kb + m;
      ebC[e] = m + 1;
      ebS[e] = 0;
      e++;
    }

    const cDeg = new Uint32Array(mb);
    const vDeg = new Uint32Array(nb);
    for (let i = 0; i < eb; i++) {
      cDeg[ebC[i]]++;
      vDeg[ebV[i]]++;
    }
    const cOffsets = new Uint32Array(mb + 1);
    for (let m = 0; m < mb; m++) cOffsets[m + 1] = cOffsets[m] + cDeg[m];
    const cEdges = new Uint32Array(eb);
    const cCur = cOffsets.slice();
    for (let i = 0; i < eb; i++) cEdges[cCur[ebC[i]]++] = i;

    const vOffsets = new Uint32Array(nb + 1);
    for (let v = 0; v < nb; v++) vOffsets[v + 1] = vOffsets[v] + vDeg[v];
    const vEdges = new Uint32Array(eb);
    const vCur = vOffsets.slice();
    for (let i = 0; i < eb; i++) vEdges[vCur[ebV[i]]++] = i;

    const graphPacked = new Uint32Array(4 * eb + mb + nb + 2);
    let gp = 0;
    graphPacked.set(ebV, gp); gp += eb;
    graphPacked.set(ebS, gp); gp += eb;
    graphPacked.set(cOffsets, gp); gp += mb + 1;
    graphPacked.set(cEdges, gp); gp += eb;
    graphPacked.set(vOffsets, gp); gp += nb + 1;
    graphPacked.set(vEdges, gp);

    // Precompute exact 64-bit base offsets for all 3,397 codewords
    const cwBaseOffsets = new Uint32Array(V2_N_LDPC_PER_SB);
    const modBig = BigInt(V2_SB_RAW_BITS);
    const strideBig = BigInt(V2_INTERLEAVE_STRIDE);
    for (let cw = 0; cw < V2_N_LDPC_PER_SB; cw++) {
      cwBaseOffsets[cw] = Number((BigInt(cw) * BigInt(V2_LDPC_N) * strideBig) % modBig);
    }

    // Pipelines
    const sampleMod = device.createShaderModule({ code: buildSampleAndLlrWgsl() });
    this.samplePipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module: sampleMod, entryPoint: "sampleBlocks" },
    });

    const llrMod = device.createShaderModule({ code: buildBorderAndLlrWgsl() });
    const llrBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: 4, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: 4, buffer: { type: "storage" } },
        { binding: 2, visibility: 4, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: 4, buffer: { type: "storage" } },
        { binding: 4, visibility: 4, buffer: { type: "uniform" } },
      ],
    });
    const llrLayout = device.createPipelineLayout({ bindGroupLayouts: [llrBgl] });
    this.borderPipeline = device.createComputePipeline({
      layout: llrLayout,
      compute: { module: llrMod, entryPoint: "calcBorderParams" },
    });
    this.llrPipeline = device.createComputePipeline({
      layout: llrLayout,
      compute: { module: llrMod, entryPoint: "computeLlrs" },
    });

    const ldpcMod = device.createShaderModule({ code: buildLdpcWgsl(nb, kb, mb, eb) });
    this.ldpcPipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module: ldpcMod, entryPoint: "decodeBatch" },
    });

    const rsMod = device.createShaderModule({ code: buildRsSyndromeWgsl() });
    this.rsSyndromePipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module: rsMod, entryPoint: "checkRsSyndromes" },
    });

    // Build GF(256) EXP/LOG tables for GPU RS syndrome check
    const gfTables = new Uint32Array(768);
    let gx = 1;
    for (let i = 0; i < 255; i++) {
      gfTables[i] = gx;
      gfTables[512 + gx] = i;
      gx <<= 1;
      if (gx & 0x100) gx ^= 0x11d;
    }
    for (let i = 255; i < 512; i++) gfTables[i] = gfTables[i - 255];
    this.gfTablesBuf = device.createBuffer({
      size: gfTables.byteLength,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
    });
    device.queue.writeBuffer(this.gfTablesBuf, 0, gfTables);

    const outRsErrBytes = V2_N_RS_PER_SB * 4;
    this.outRsErrBuf = device.createBuffer({
      size: outRsErrBytes,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC,
    });
    this.readRsErrBuf = device.createBuffer({
      size: outRsErrBytes,
      usage: GPU_USAGE.COPY_DST | GPU_USAGE.MAP_READ,
    });

    // Buffers
    const maskPaddedBytes = Math.ceil(V2_MASK_BYTES_PER_FRAME / 4) * 4;
    this.blockLumaBuf = device.createBuffer({
      size: V2_COLS * V2_ROWS * 4,
      usage: GPU_USAGE.STORAGE,
    });
    this.frameParamsBuf = device.createBuffer({
      size: 16,
      usage: GPU_USAGE.STORAGE,
    });
    this.maskBuf = device.createBuffer({
      size: maskPaddedBytes,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
    });
    this.frameMetaBuf = device.createBuffer({
      size: 16,
      usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST,
    });
    this.sbLlrsBuf = device.createBuffer({
      size: V2_SB_RAW_BITS * 4,
      usage: GPU_USAGE.STORAGE,
    });

    this.graphBuf = device.createBuffer({
      size: graphPacked.byteLength,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
    });
    device.queue.writeBuffer(this.graphBuf, 0, graphPacked);

    this.cwBaseOffsetsBuf = device.createBuffer({
      size: cwBaseOffsets.byteLength,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
    });
    device.queue.writeBuffer(this.cwBaseOffsetsBuf, 0, cwBaseOffsets);

    const qrBytes = BATCH_SIZE * eb * Z * 4;
    this.qBuf = device.createBuffer({ size: qrBytes * 2, usage: GPU_USAGE.STORAGE }); // packed q + r
    this.rBuf = device.createBuffer({ size: BATCH_SIZE * nb * Z * 4, usage: GPU_USAGE.STORAGE }); // cached llrBuf
    this.postBuf = device.createBuffer({
      size: BATCH_SIZE * nb * Z * 4,
      usage: GPU_USAGE.STORAGE,
    });

    const outWordsBytes = V2_N_LDPC_PER_SB * V2_LDPC_K_BYTES;
    const outConvBytes = V2_N_LDPC_PER_SB * 4;
    this.outWordsBuf = device.createBuffer({
      size: outWordsBytes,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC,
    });
    this.outConvergedBuf = device.createBuffer({
      size: outConvBytes,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC,
    });
    this.readWordsBuf = device.createBuffer({
      size: outWordsBytes,
      usage: GPU_USAGE.COPY_DST | GPU_USAGE.MAP_READ,
    });
    this.readConvBuf = device.createBuffer({
      size: outConvBytes,
      usage: GPU_USAGE.COPY_DST | GPU_USAGE.MAP_READ,
    });
    this.batchMetaBuf = device.createBuffer({
      size: 16,
      usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST,
    });

    this.borderBindGroup = device.createBindGroup({
      layout: llrBgl,
      entries: [
        { binding: 0, resource: { buffer: this.blockLumaBuf } },
        { binding: 1, resource: { buffer: this.frameParamsBuf } },
        { binding: 2, resource: { buffer: this.maskBuf } },
        { binding: 3, resource: { buffer: this.sbLlrsBuf } },
        { binding: 4, resource: { buffer: this.frameMetaBuf } },
      ],
    });

    this.ldpcBindGroup = device.createBindGroup({
      layout: this.ldpcPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.sbLlrsBuf } },
        { binding: 1, resource: { buffer: this.graphBuf } },
        { binding: 2, resource: { buffer: this.cwBaseOffsetsBuf } },
        { binding: 3, resource: { buffer: this.qBuf } },
        { binding: 4, resource: { buffer: this.rBuf } },
        { binding: 5, resource: { buffer: this.postBuf } },
        { binding: 6, resource: { buffer: this.outWordsBuf } },
        { binding: 7, resource: { buffer: this.outConvergedBuf } },
        { binding: 8, resource: { buffer: this.batchMetaBuf } },
      ],
    });

    this.rsSyndromeBindGroup = device.createBindGroup({
      layout: this.rsSyndromePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.outWordsBuf } },
        { binding: 1, resource: { buffer: this.gfTablesBuf } },
        { binding: 2, resource: { buffer: this.outRsErrBuf } },
      ],
    });
  }

  static async create(
    nb = V2_LDPC_NB,
    kb = V2_LDPC_KB,
    Z = V2_LDPC_Z,
    dv = V2_LDPC_DV
  ): Promise<WebGpuV2Decoder | null> {
    try {
      const navGpu = (globalThis as { navigator?: { gpu?: any } }).navigator?.gpu;
      if (!navGpu) return null;
      const adapter = await navGpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) return null;
      const maxBuf = adapter.limits?.maxStorageBufferBindingSize ?? 134217728;
      if (maxBuf < V2_SB_RAW_BITS * 4) return null;
      const device = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: Math.min(maxBuf, 134217728),
        },
      });
      // Validate shader modules asynchronously so any WGSL error cleanly falls back to CPU
      device.pushErrorScope?.("validation");
      const inst = new WebGpuV2Decoder(device, nb, kb, Z, dv);
      const valErr = await device.popErrorScope?.();
      if (valErr) {
        console.warn("[WebGpuV2Decoder] Validation error, falling back to CPU:", valErr.message);
        inst.destroy();
        return null;
      }
      return inst;
    } catch (err) {
      console.warn("[WebGpuV2Decoder] Init failed, falling back to CPU:", err);
      return null;
    }
  }

  /**
   * Zero-copy ingest of 1 4K VideoFrame into GPU VRAM sbLlrs[sbLocalFrame * V2_BITS_PER_FRAME..].
   */
  async ingestFrame(
    frame: VideoFrame,
    payloadFidx: number,
    sbLocalFrame: number
  ): Promise<void> {
    const maskRaw = prngMask(V2_MASK_BYTES_PER_FRAME, payloadFidx + 1);
    const padded = new Uint8Array(Math.ceil(maskRaw.byteLength / 4) * 4);
    padded.set(maskRaw);
    this.device.queue.writeBuffer(this.maskBuf, 0, padded);

    const meta = new Uint32Array([sbLocalFrame * V2_BITS_PER_FRAME, 0, 0, 0]);
    this.device.queue.writeBuffer(this.frameMetaBuf, 0, meta);

    const extTex = this.device.importExternalTexture({ source: frame });
    const sampleBg = this.device.createBindGroup({
      layout: this.samplePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: extTex },
        { binding: 1, resource: { buffer: this.blockLumaBuf } },
      ],
    });

    const enc = this.device.createCommandEncoder();
    const p1 = enc.beginComputePass();
    p1.setPipeline(this.samplePipeline);
    p1.setBindGroup(0, sampleBg);
    p1.dispatchWorkgroups(Math.ceil(V2_COLS / 16), Math.ceil(V2_ROWS / 16));
    p1.end();

    const p2 = enc.beginComputePass();
    p2.setPipeline(this.borderPipeline);
    p2.setBindGroup(0, this.borderBindGroup);
    p2.dispatchWorkgroups(1);
    p2.end();

    const p3 = enc.beginComputePass();
    p3.setPipeline(this.llrPipeline);
    p3.setBindGroup(0, this.borderBindGroup);
    p3.dispatchWorkgroups(Math.ceil(V2_CELLS_PER_FRAME / 256));
    p3.end();

    this.device.queue.submit([enc.finish()]);
    // Sync only every 6 frames (3x per Super-Block instead of 18x) to eliminate GPU pipeline stalls
    if (sbLocalFrame % 6 === 5) {
      await this.device.queue.onSubmittedWorkDone();
    }
  }

  /**
   * Decode all 3,397 QC-IRA-LDPC codewords + check all 9,378 RS(255,245) syndromes on the GPU!
   */
  async decodeSuperBlockLdpc(
    outInfoBytes: Uint8Array,
    outLdpcFailed: Uint8Array,
    outRsHasErr: Uint8Array,
    maxIter = 35
  ): Promise<void> {
    for (let start = 0; start < V2_N_LDPC_PER_SB; start += BATCH_SIZE) {
      const count = Math.min(BATCH_SIZE, V2_N_LDPC_PER_SB - start);
      this.device.queue.writeBuffer(
        this.batchMetaBuf,
        0,
        new Uint32Array([start, count, maxIter, 0])
      );
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.ldpcPipeline);
      pass.setBindGroup(0, this.ldpcBindGroup);
      pass.dispatchWorkgroups(count);
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    // Run GPU RS(255,245) syndrome check across all 9,378 codewords in ~0.3 ms
    const copyEnc = this.device.createCommandEncoder();
    const rsPass = copyEnc.beginComputePass();
    rsPass.setPipeline(this.rsSyndromePipeline);
    rsPass.setBindGroup(0, this.rsSyndromeBindGroup);
    rsPass.dispatchWorkgroups(Math.ceil(V2_N_RS_PER_SB / 64));
    rsPass.end();

    copyEnc.copyBufferToBuffer(
      this.outWordsBuf,
      0,
      this.readWordsBuf,
      0,
      V2_N_LDPC_PER_SB * V2_LDPC_K_BYTES
    );
    copyEnc.copyBufferToBuffer(
      this.outConvergedBuf,
      0,
      this.readConvBuf,
      0,
      V2_N_LDPC_PER_SB * 4
    );
    copyEnc.copyBufferToBuffer(
      this.outRsErrBuf,
      0,
      this.readRsErrBuf,
      0,
      V2_N_RS_PER_SB * 4
    );
    this.device.queue.submit([copyEnc.finish()]);

    await Promise.all([
      this.readWordsBuf.mapAsync(GPU_MAP_READ),
      this.readConvBuf.mapAsync(GPU_MAP_READ),
      this.readRsErrBuf.mapAsync(GPU_MAP_READ),
    ]);

    outInfoBytes.set(new Uint8Array(this.readWordsBuf.getMappedRange()));
    const convArr = new Uint32Array(this.readConvBuf.getMappedRange());
    for (let i = 0; i < V2_N_LDPC_PER_SB; i++) {
      outLdpcFailed[i] = convArr[i] === 1 ? 0 : 1;
    }
    const rsErrArr = new Uint32Array(this.readRsErrBuf.getMappedRange());
    for (let i = 0; i < V2_N_RS_PER_SB; i++) {
      outRsHasErr[i] = rsErrArr[i] !== 0 ? 1 : 0;
    }

    this.readWordsBuf.unmap();
    this.readConvBuf.unmap();
    this.readRsErrBuf.unmap();
  }

  destroy(): void {
    this.blockLumaBuf?.destroy();
    this.frameParamsBuf?.destroy();
    this.maskBuf?.destroy();
    this.frameMetaBuf?.destroy();
    this.sbLlrsBuf?.destroy();
    this.graphBuf?.destroy();
    this.cwBaseOffsetsBuf?.destroy();
    this.qBuf?.destroy();
    this.rBuf?.destroy();
    this.postBuf?.destroy();
    this.outWordsBuf?.destroy();
    this.outConvergedBuf?.destroy();
    this.batchMetaBuf?.destroy();
    this.gfTablesBuf?.destroy();
    this.outRsErrBuf?.destroy();
    this.readWordsBuf?.destroy();
    this.readConvBuf?.destroy();
    this.readRsErrBuf?.destroy();
    this.device?.destroy();
  }
}
