/**
 * VideoShardsLLM v2-4K Bit-Exact Browser Protocol & Decoder
 *
 * Matches encoder/v2_protocol.py 100%:
 *  - 3840x2160 (4K UHD) @ 6 fps, 4x4 Gray-Coded PAM-8 ([18,49,80,111,142,173,204,235])
 *  - 36-frame (6.0s) warm-up preamble + 18-frame (3.0s) Super-Blocks
 *  - Border-calibrated zero-wraparound sigma_f + Max-Log-MAP BICM-LLR
 *  - Algebraic coprime bit deinterleaver (0 MB lookup table!)
 *  - Z=64 Quasi-Cyclic IRA-LDPC (nb=128, kb=88, N=8192, K=5632, dv=3) via xorshift32
 *  - Syndrome-guided Erasure RS(255, 245) outer decoder
 *  - Streaming VS2Z Adaptive Byte-Shuffle (raw / stride-2 / stride-4) + native DecompressionStream('deflate')
 */

import { prngMask } from "./protocol";

export const V2_WIDTH = 3840;
export const V2_HEIGHT = 2160;
export const V2_BLOCK = 4;
export const V2_FPS = 6;
export const V2_WARMUP_FRAMES = 36;
export const V2_SB_FRAMES = 18;

export const V2_COLS = V2_WIDTH / V2_BLOCK; // 960
export const V2_ROWS = V2_HEIGHT / V2_BLOCK; // 540
export const V2_INNER_COLS = V2_COLS - 2; // 958
export const V2_INNER_ROWS = V2_ROWS - 2; // 538
export const V2_CELLS_PER_FRAME = V2_INNER_ROWS * V2_INNER_COLS; // 515,404
export const V2_BITS_PER_FRAME = V2_CELLS_PER_FRAME * 3; // 1,546,212
export const V2_MASK_BYTES_PER_FRAME = (V2_BITS_PER_FRAME + 7) >> 3; // 193,277
export const V2_SB_RAW_BITS = V2_SB_FRAMES * V2_BITS_PER_FRAME; // 27,831,816

export const V2_LDPC_NB = 128;
export const V2_LDPC_KB = 88;
export const V2_LDPC_Z = 64;
export const V2_LDPC_DV = 3;
export const V2_LDPC_N = V2_LDPC_NB * V2_LDPC_Z; // 8192
export const V2_LDPC_K = V2_LDPC_KB * V2_LDPC_Z; // 5632
export const V2_LDPC_K_BYTES = V2_LDPC_K / 8; // 704
export const V2_LDPC_SEED = 0x5653324b;

export const V2_RS_NSIZE = 255;
export const V2_RS_NSYM = 10;
export const V2_RS_K = V2_RS_NSIZE - V2_RS_NSYM; // 245

export const V2_N_LDPC_PER_SB = Math.floor(V2_SB_RAW_BITS / V2_LDPC_N); // 3,397
export const V2_SB_INFO_BYTES = V2_N_LDPC_PER_SB * V2_LDPC_K_BYTES; // 2,391,488
export const V2_N_RS_PER_SB = Math.floor(V2_SB_INFO_BYTES / V2_RS_NSIZE); // 9,378
export const V2_SB_CAP_BYTES = V2_N_RS_PER_SB * V2_RS_K; // 2,297,610
export const V2_INTERLEAVE_STRIDE = 1549949;

const S0_B0 = [18, 49, 80, 111];
const S1_B0 = [142, 173, 204, 235];
const S0_B1 = [18, 49, 204, 235];
const S1_B1 = [80, 111, 142, 173];
const S0_B2 = [18, 111, 142, 235];
const S1_B2 = [49, 80, 173, 204];

function xorshift32Next(state: number): number {
  let x = state >>> 0;
  x ^= (x << 13) >>> 0;
  x ^= x >>> 17;
  x ^= (x << 5) >>> 0;
  return x >>> 0;
}

/**
 * Exact cross-language deterministic QC-IRA-LDPC protograph matching encoder/v2_protocol.py.
 */
export function buildV2QcProtograph(
  nb = V2_LDPC_NB,
  kb = V2_LDPC_KB,
  Z = V2_LDPC_Z,
  dv = V2_LDPC_DV,
  seed = V2_LDPC_SEED
): { dataCBlk: Int32Array; dataShifts: Int32Array } {
  const mb = nb - kb;
  let state = seed >>> 0;
  if (state === 0) state = 0x9e3779b9;

  const totalEdges = kb * dv;
  const pool = new Int32Array(totalEdges);
  let pos = 0;
  while (pos < totalEdges) {
    const arr = new Int32Array(mb);
    for (let i = 0; i < mb; i++) arr[i] = i;
    for (let i = mb - 1; i > 0; i--) {
      state = xorshift32Next(state);
      const j = state % (i + 1);
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    const take = Math.min(mb, totalEdges - pos);
    for (let t = 0; t < take; t++) pool[pos + t] = arr[t];
    pos += take;
  }

  const dataCBlk = pool;
  for (let col = 0; col < kb; col++) {
    const seen = new Set<number>();
    for (let j = 0; j < dv; j++) {
      let r = dataCBlk[col * dv + j];
      while (seen.has(r)) {
        state = xorshift32Next(state);
        r = state % mb;
      }
      dataCBlk[col * dv + j] = r;
      seen.add(r);
    }
  }

  const dataShifts = new Int32Array(totalEdges);
  for (let i = 0; i < totalEdges; i++) {
    state = xorshift32Next(state);
    dataShifts[i] = state % Z;
  }

  return { dataCBlk, dataShifts };
}

/**
 * Fast Z=64 Contiguous-Array Normalized Min-Sum QC-IRA-LDPC Decoder.
 * Processes 1 codeword at a time in L1-cache-resident Float32Arrays (zero GC pressure!).
 */
export class V2QcLdpcDecoder {
  readonly nb: number;
  readonly kb: number;
  readonly mb: number;
  readonly Z: number;
  readonly N: number;
  readonly K: number;
  readonly Eb: number;

  private ebV: Int32Array;
  private ebS: Int32Array;
  private cOffsets: Int32Array;
  private cEdges: Int32Array;
  private vOffsets: Int32Array;
  private vEdges: Int32Array;

  // Reusable scratch buffers (zero allocation per codeword!)
  private q: Float32Array;
  private r: Float32Array;
  private post: Float32Array;
  private hard: Uint8Array;

  constructor(nb = V2_LDPC_NB, kb = V2_LDPC_KB, Z = V2_LDPC_Z, dv = V2_LDPC_DV) {
    this.nb = nb;
    this.kb = kb;
    this.mb = nb - kb;
    this.Z = Z;
    this.N = nb * Z;
    this.K = kb * Z;

    const { dataCBlk, dataShifts } = buildV2QcProtograph(nb, kb, Z, dv, V2_LDPC_SEED);
    const dataEdges = kb * dv;
    this.Eb = dataEdges + this.mb + (this.mb - 1);

    this.ebV = new Int32Array(this.Eb);
    const ebC = new Int32Array(this.Eb);
    this.ebS = new Int32Array(this.Eb);

    let e = 0;
    for (let col = 0; col < kb; col++) {
      for (let j = 0; j < dv; j++) {
        this.ebV[e] = col;
        ebC[e] = dataCBlk[col * dv + j];
        this.ebS[e] = dataShifts[col * dv + j];
        e++;
      }
    }
    for (let m = 0; m < this.mb; m++) {
      this.ebV[e] = kb + m;
      ebC[e] = m;
      this.ebS[e] = 0;
      e++;
    }
    for (let m = 0; m < this.mb - 1; m++) {
      this.ebV[e] = kb + m;
      ebC[e] = m + 1;
      this.ebS[e] = 0;
      e++;
    }

    // Build CSR adjacency for check blocks and variable blocks
    const cDeg = new Int32Array(this.mb);
    const vDeg = new Int32Array(this.nb);
    for (let i = 0; i < this.Eb; i++) {
      cDeg[ebC[i]]++;
      vDeg[this.ebV[i]]++;
    }
    this.cOffsets = new Int32Array(this.mb + 1);
    for (let m = 0; m < this.mb; m++) this.cOffsets[m + 1] = this.cOffsets[m] + cDeg[m];
    this.cEdges = new Int32Array(this.Eb);
    const cCur = this.cOffsets.slice();
    for (let i = 0; i < this.Eb; i++) this.cEdges[cCur[ebC[i]]++] = i;

    this.vOffsets = new Int32Array(this.nb + 1);
    for (let v = 0; v < this.nb; v++) this.vOffsets[v + 1] = this.vOffsets[v] + vDeg[v];
    this.vEdges = new Int32Array(this.Eb);
    const vCur = this.vOffsets.slice();
    for (let i = 0; i < this.Eb; i++) this.vEdges[vCur[this.ebV[i]]++] = i;

    this.q = new Float32Array(this.Eb * Z);
    this.r = new Float32Array(this.Eb * Z);
    this.post = new Float32Array(this.N);
    this.hard = new Uint8Array(this.N);
  }

  /**
   * Decode one 8192-bit LLR codeword into K/8 (704) bytes written at outBytes[outOffset..].
   * Returns true if syndrome converged to 0.
   */
  decodeOne(
    llr: Float32Array,
    outBytes: Uint8Array,
    outOffset: number,
    maxIter = 35,
    alpha = 0.75
  ): boolean {
    const Z = this.Z;
    const Eb = this.Eb;
    const q = this.q;
    const r = this.r;
    const post = this.post;
    const hard = this.hard;

    const zMask = Z - 1;

    // 0) Instant Iteration-0 hard-decision syndrome check (skips all BP passes on clean codewords!)
    for (let i = 0; i < this.N; i++) {
      hard[i] = llr[i] < 0 ? 1 : 0;
    }
    let clean = true;
    for (let m = 0; m < this.mb && clean; m++) {
      const start = this.cOffsets[m];
      const end = this.cOffsets[m + 1];
      for (let z = 0; z < Z; z++) {
        let syn = 0;
        for (let p = start; p < end; p++) {
          const eIdx = this.cEdges[p];
          syn ^= hard[this.ebV[eIdx] * Z + ((z - this.ebS[eIdx]) & zMask)];
        }
        if (syn !== 0) {
          clean = false;
          break;
        }
      }
    }
    if (clean) {
      const kBytes = this.K >>> 3;
      for (let bi = 0; bi < kBytes; bi++) {
        const o = bi << 3;
        outBytes[outOffset + bi] =
          (hard[o] << 7) |
          (hard[o + 1] << 6) |
          (hard[o + 2] << 5) |
          (hard[o + 3] << 4) |
          (hard[o + 4] << 3) |
          (hard[o + 5] << 2) |
          (hard[o + 6] << 1) |
          hard[o + 7];
      }
      return true;
    }

    // Initialize q in check-lane alignment: q[e*Z + z] = llr[v*Z + (z - s) & (Z-1)]
    for (let e = 0; e < Eb; e++) {
      const vBase = this.ebV[e] * Z;
      const s = this.ebS[e];
      const qBase = e * Z;
      for (let z = 0; z < Z; z++) {
        q[qBase + z] = llr[vBase + ((z - s) & zMask)];
      }
    }

    let converged = false;
    for (let iter = 0; iter < maxIter; iter++) {
      // 1) Check-node update (Normalized Min-Sum across all Z=64 lanes)
      for (let m = 0; m < this.mb; m++) {
        const start = this.cOffsets[m];
        const end = this.cOffsets[m + 1];
        for (let z = 0; z < Z; z++) {
          let min1 = 1e9;
          let min2 = 1e9;
          let idx1 = -1;
          let signProd = 1;
          for (let p = start; p < end; p++) {
            const val = q[this.cEdges[p] * Z + z];
            const av = val < 0 ? -val : val;
            if (val < 0) signProd = -signProd;
            if (av < min1) {
              min2 = min1;
              min1 = av;
              idx1 = p;
            } else if (av < min2) {
              min2 = av;
            }
          }
          const aMin1 = alpha * min1;
          const aMin2 = alpha * min2;
          for (let p = start; p < end; p++) {
            const eIdx = this.cEdges[p];
            const val = q[eIdx * Z + z];
            const sgn = val < 0 ? -signProd : signProd;
            r[eIdx * Z + z] = sgn * (p === idx1 ? aMin2 : aMin1);
          }
        }
      }

      // 2) Variable-node update + hard decision
      for (let v = 0; v < this.nb; v++) {
        const start = this.vOffsets[v];
        const end = this.vOffsets[v + 1];
        const vBase = v * Z;
        for (let z = 0; z < Z; z++) {
          let sum = llr[vBase + z];
          for (let p = start; p < end; p++) {
            const eIdx = this.vEdges[p];
            sum += r[eIdx * Z + ((z + this.ebS[eIdx]) & zMask)];
          }
          post[vBase + z] = sum;
          hard[vBase + z] = sum < 0 ? 1 : 0;
        }
      }

      // 3) Early-exit syndrome check
      let allZero = true;
      for (let m = 0; m < this.mb && allZero; m++) {
        const start = this.cOffsets[m];
        const end = this.cOffsets[m + 1];
        for (let z = 0; z < Z; z++) {
          let syn = 0;
          for (let p = start; p < end; p++) {
            const eIdx = this.cEdges[p];
            syn ^= hard[this.ebV[eIdx] * Z + ((z - this.ebS[eIdx]) & zMask)];
          }
          if (syn !== 0) {
            allZero = false;
            break;
          }
        }
      }
      if (allZero) {
        converged = true;
        break;
      }

      // 4) Update q = post - r (shifted back to check-lane alignment)
      for (let e = 0; e < Eb; e++) {
        const vBase = this.ebV[e] * Z;
        const s = this.ebS[e];
        const eBase = e * Z;
        for (let z = 0; z < Z; z++) {
          q[eBase + z] = post[vBase + ((z - s) & zMask)] - r[eBase + z];
        }
      }
    }

    // Pack K information bits (MSB-first) into outBytes[outOffset..]
    const kBytes = this.K >>> 3;
    for (let bi = 0; bi < kBytes; bi++) {
      const o = bi << 3;
      outBytes[outOffset + bi] =
        (hard[o] << 7) |
        (hard[o + 1] << 6) |
        (hard[o + 2] << 5) |
        (hard[o + 3] << 4) |
        (hard[o + 4] << 3) |
        (hard[o + 5] << 2) |
        (hard[o + 6] << 1) |
        hard[o + 7];
    }
    return converged;
  }
}

// ── GF(256) Syndrome-Guided Erasure RS(255, 245) Decoder ─────────────────────
const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
{
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) GF_EXP[i] = GF_EXP[i - 255];
}
function gfMul(a: number, b: number): number {
  return a === 0 || b === 0 ? 0 : GF_EXP[GF_LOG[a] + GF_LOG[b]];
}
function gfDiv(a: number, b: number): number {
  if (a === 0) return 0;
  return GF_EXP[(GF_LOG[a] + 255 - GF_LOG[b]) % 255];
}
function gfPow(a: number, p: number): number {
  return GF_EXP[(GF_LOG[a] * p) % 255];
}
function gfPolyMul(p: Uint8Array, q: Uint8Array): Uint8Array {
  const r = new Uint8Array(p.length + q.length - 1);
  for (let j = 0; j < q.length; j++) {
    for (let i = 0; i < p.length; i++) r[i + j] ^= gfMul(p[i], q[j]);
  }
  return r;
}
function gfPolyEval(poly: Uint8Array, x: number): number {
  let y = poly[0];
  for (let i = 1; i < poly.length; i++) y = gfMul(y, x) ^ poly[i];
  return y;
}

/**
 * Decode a 255-byte RS(255, 245) codeword with optional known erasure positions (from unconverged LDPC blocks!).
 * Returns number of corrected bytes, or -1 if uncorrectable.
 */
export function rsDecodeWithErasures(
  cw: Uint8Array,
  nsym: number,
  erasePos: number[]
): number {
  const n = cw.length; // 255
  const synd = new Uint8Array(nsym);
  let hasErr = false;
  for (let i = 0; i < nsym; i++) {
    const s = gfPolyEval(cw, GF_EXP[i]); // fcr = 0
    synd[i] = s;
    if (s !== 0) hasErr = true;
  }
  if (!hasErr) return 0;

  // Build erasure locator polynomial Lambda_e(x) = prod(1 - X_k * x)
  const useErase = erasePos.length > 0 && erasePos.length <= nsym;
  let errLoc: Uint8Array = new Uint8Array([1]);
  const ePosList = useErase ? erasePos : [];
  for (const pos of ePosList) {
    const xk = GF_EXP[(n - 1 - pos) % 255];
    errLoc = gfPolyMul(errLoc, new Uint8Array([xk, 1]));
  }

  // Use Forney + Berlekamp-Massey in ascending degree order for clarity
  // Convert synd to ascending: S(x) = sum_{i=0}^{nsym-1} synd[i] * x^i
  const nE = ePosList.length;
  // Compute Forney syndromes T(x) = S(x) * Lambda_e(x) mod x^nsym
  // In ascending order, Lambda_e_asc[k] = errLoc[errLoc.length - 1 - k]
  const lamE = new Uint8Array(errLoc.length);
  for (let i = 0; i < errLoc.length; i++) lamE[i] = errLoc[errLoc.length - 1 - i];

  // Berlekamp-Massey for remaining errors (if 2*t + nE <= nsym)
  let C: Uint8Array = lamE.slice();
  let B: Uint8Array = lamE.slice();
  let L = nE;
  let mShift = 1;
  let bVal = 1;
  for (let k = nE; k < nsym; k++) {
    let d = synd[k];
    for (let i = 1; i <= L && i < C.length; i++) {
      d ^= gfMul(C[i], synd[k - i]);
    }
    if (d === 0) {
      mShift++;
    } else {
      const T = C.slice();
      const coef = gfDiv(d, bVal);
      const needed = Math.max(C.length, B.length + mShift);
      if (C.length < needed) {
        const nc = new Uint8Array(needed);
        nc.set(C);
        C = nc;
      }
      for (let i = 0; i < B.length; i++) {
        C[i + mShift] ^= gfMul(coef, B[i]);
      }
      if (2 * (L - nE) + nE <= k) {
        L = k + 1 - (L - nE);
        B = T;
        bVal = d;
        mShift = 1;
      } else {
        mShift++;
      }
    }
  }

  // Chien search on C (ascending): find roots X_j^{-1} = alpha^{-pos_pow}
  const errPositions: number[] = [];
  for (let i = 0; i < n; i++) {
    // Evaluate C(alpha^{-i})
    const xInv = GF_EXP[(255 - i) % 255];
    let val = C[0];
    let xp = xInv;
    for (let j = 1; j < C.length; j++) {
      val ^= gfMul(C[j], xp);
      xp = gfMul(xp, xInv);
    }
    if (val === 0) {
      errPositions.push(n - 1 - i);
    }
  }
  if (errPositions.length !== L) return -1;

  // Compute error evaluator Omega(x) = S(x) * C(x) mod x^nsym
  const omega = new Uint8Array(nsym);
  for (let i = 0; i < nsym; i++) {
    let acc = 0;
    for (let j = 0; j < C.length && j <= i; j++) {
      acc ^= gfMul(C[j], synd[i - j]);
    }
    omega[i] = acc;
  }

  // Formal derivative C'(x) in GF(2^8): odd indices shift down
  for (const pos of errPositions) {
    const pwr = n - 1 - pos;
    const xInv = GF_EXP[(255 - pwr) % 255];
    const X = GF_EXP[pwr % 255];
    // Evaluate Omega(xInv)
    let num = omega[0];
    let xp = xInv;
    for (let j = 1; j < omega.length; j++) {
      num ^= gfMul(omega[j], xp);
      xp = gfMul(xp, xInv);
    }
    // Evaluate C'(xInv) = sum_{odd j} C[j] * xInv^{j-1}
    let den = 0;
    let xp2 = 1;
    const xInv2 = gfMul(xInv, xInv);
    for (let j = 1; j < C.length; j += 2) {
      den ^= gfMul(C[j], xp2);
      xp2 = gfMul(xp2, xInv2);
    }
    if (den === 0) return -1;
    // fcr = 0 => mag = X * Omega(X^{-1}) / C'(X^{-1})
    const mag = gfMul(X, gfDiv(num, den));
    cw[pos] ^= mag;
  }

  // Final syndrome verify
  for (let i = 0; i < nsym; i++) {
    if (gfPolyEval(cw, GF_EXP[i]) !== 0) return -1;
  }
  return errPositions.length;
}

/**
 * Extract 4x4 Gray PAM-8 Max-Log-MAP BICM-LLRs from a 3840x2160 Y plane (with border-calibrated sigma_f).
 * Writes V2_BITS_PER_FRAME (1,546,212) floats into outLlrs[outOffset..].
 */
export function extractV2FrameLlrsFromYPlane(
  yPlane: Uint8Array,
  rowStride: number,
  frameIdx: number,
  outLlrs: Float32Array,
  outOffset: number
): number {
  // 1) Measure border noise std from top/bottom/left/right 4x4 checkerboard border (zero wraparound!)
  let sumSq = 0;
  let sum = 0;
  let cnt = 0;
  const sampleBorderCell = (r: number, c: number) => {
    const exp = ((r + c) & 1) !== 0 ? 235 : 16;
    const y0 = r * V2_BLOCK;
    const x0 = c * V2_BLOCK;
    for (let dy = 0; dy < V2_BLOCK; dy++) {
      const rowOff = (y0 + dy) * rowStride + x0;
      for (let dx = 0; dx < V2_BLOCK; dx++) {
        const d = yPlane[rowOff + dx] - exp;
        sum += d;
        sumSq += d * d;
        cnt++;
      }
    }
  };
  for (let c = 0; c < V2_COLS; c++) {
    sampleBorderCell(0, c);
    sampleBorderCell(V2_ROWS - 1, c);
  }
  for (let r = 1; r < V2_ROWS - 1; r++) {
    sampleBorderCell(r, 0);
    sampleBorderCell(r, V2_COLS - 1);
  }
  const meanErr = sum / cnt;
  const variance = Math.max(0, sumSq / cnt - meanErr * meanErr);
  const sig = Math.max(2.5, Math.sqrt(variance) * 0.75);
  const inv2Var = 1.0 / (2.0 * sig * sig);

  // 2) Compute 4x4 cell means -> exact 3-bit PAM-8 Max-Log-MAP LLRs + XOR dewhitening
  const maskBytes = prngMask(V2_MASK_BYTES_PER_FRAME, frameIdx + 1);
  let bitCursor = 0;
  for (let r = 0; r < V2_INNER_ROWS; r++) {
    const y0 = (r + 1) * V2_BLOCK;
    const r0 = y0 * rowStride;
    const r1 = (y0 + 1) * rowStride;
    const r2 = (y0 + 2) * rowStride;
    const r3 = (y0 + 3) * rowStride;
    for (let c = 0; c < V2_INNER_COLS; c++) {
      const x0 = (c + 1) * V2_BLOCK;
      const cellSum =
        yPlane[r0 + x0] + yPlane[r0 + x0 + 1] + yPlane[r0 + x0 + 2] + yPlane[r0 + x0 + 3] +
        yPlane[r1 + x0] + yPlane[r1 + x0 + 1] + yPlane[r1 + x0 + 2] + yPlane[r1 + x0 + 3] +
        yPlane[r2 + x0] + yPlane[r2 + x0 + 1] + yPlane[r2 + x0 + 2] + yPlane[r2 + x0 + 3] +
        yPlane[r3 + x0] + yPlane[r3 + x0 + 1] + yPlane[r3 + x0 + 2] + yPlane[r3 + x0 + 3];
      const m = cellSum * 0.0625;

      // Exact min squared distance to S0 vs S1 for each of the 3 Gray bits
      const l0 = computeBitLlr(m, S0_B0, S1_B0, inv2Var);
      const l1 = computeBitLlr(m, S0_B1, S1_B1, inv2Var);
      const l2 = computeBitLlr(m, S0_B2, S1_B2, inv2Var);

      const m0 = (maskBytes[bitCursor >> 3] >> (7 - (bitCursor & 7))) & 1;
      outLlrs[outOffset + bitCursor] = m0 ? -l0 : l0;
      bitCursor++;

      const m1 = (maskBytes[bitCursor >> 3] >> (7 - (bitCursor & 7))) & 1;
      outLlrs[outOffset + bitCursor] = m1 ? -l1 : l1;
      bitCursor++;

      const m2 = (maskBytes[bitCursor >> 3] >> (7 - (bitCursor & 7))) & 1;
      outLlrs[outOffset + bitCursor] = m2 ? -l2 : l2;
      bitCursor++;
    }
  }
  return sig;
}

function computeBitLlr(m: number, s0: number[], s1: number[], inv2Var: number): number {
  let d0 = 1e9;
  for (let i = 0; i < 4; i++) {
    const t = m - s0[i];
    const sq = t * t;
    if (sq < d0) d0 = sq;
  }
  let d1 = 1e9;
  for (let i = 0; i < 4; i++) {
    const t = m - s1[i];
    const sq = t * t;
    if (sq < d1) d1 = sq;
  }
  const v = (d1 - d0) * inv2Var;
  return v > 25 ? 25 : v < -25 ? -25 : v;
}

/**
 * Decompress a single VS2Z block using native browser DecompressionStream('deflate') + unshuffle!
 */
export async function vs2zDecompressBlock(
  xformId: number,
  rawLen: number,
  compSlice: Uint8Array
): Promise<Uint8Array> {
  const ds = new DecompressionStream("deflate");
  const writer = ds.writable.getWriter();
  const copy = new Uint8Array(compSlice.byteLength);
  copy.set(compSlice);
  writer.write(copy);
  writer.close();

  const reader = ds.readable.getReader();
  const chunks: Uint8Array[] = [];
  let tot = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
    tot += value.byteLength;
  }
  const decomp = new Uint8Array(tot);
  let off = 0;
  for (const ch of chunks) {
    decomp.set(ch, off);
    off += ch.byteLength;
  }

  if (xformId === 0) return decomp;
  const stride = xformId === 1 ? 2 : xformId === 2 ? 4 : 0;
  if (stride === 0) throw new Error(`Unknown VS2Z transform ID: ${xformId}`);

  const out = new Uint8Array(rawLen);
  const cols = Math.floor(rawLen / stride);
  const aligned = cols * stride;
  for (let s = 0; s < stride; s++) {
    const srcBase = s * cols;
    for (let i = 0; i < cols; i++) {
      out[i * stride + s] = decomp[srcBase + i];
    }
  }
  for (let i = aligned; i < rawLen; i++) out[i] = decomp[i];
  return out;
}
