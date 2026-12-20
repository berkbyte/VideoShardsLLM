/**
 * X-Native Local LLM — Bit-compatible TypeScript Video-Shard Protocol & GF(256) RS Decoder
 *
 * Matches encoder/protocol.py 100%:
 * - 1920x1080 Luma-only (Y plane) blocks with checkerboard calibration border
 * - Supports both NV12 and I420 VideoFrame plane 0 with arbitrary row stride
 * - 32-byte header + 16-byte RS parity (48 bytes total), XOR-scrambled
 * - Byte-interleaved RS(255, 255-rsNsym) payload codewords, XOR-scrambled per frame
 */

export const FRAME_WIDTH = 1920;
export const FRAME_HEIGHT = 1080;
export const PROTOCOL_VERSION = 1;
export const HEADER_RAW_LEN = 32;
export const HEADER_RS_NSYM = 16;
export const HEADER_ENCODED_LEN = HEADER_RAW_LEN + HEADER_RS_NSYM; // 48
export const RS_NSIZE = 255;

export interface FrameGeometry {
  blockSize: number;
  rsNsym: number;
  cols: number;
  rows: number;
  innerCols: number;
  innerRows: number;
  totalInnerBytes: number;
  rsK: number;
  rsBlocksPerFrame: number;
  payloadCapacity: number;
}

export interface FrameHeader {
  version: number;
  blockSize: number;
  rsNsym: number;
  flags: number;
  shardId: number;
  frameIndex: number;
  totalFrames: number;
  payloadLen: number;
  payloadCrc: number;
}

export interface DecodedFrameResult {
  header: FrameHeader | null;
  payload: Uint8Array | null;
  rsCorrectedBytes: number;
}

export function getGeometry(blockSize = 8, rsNsym = 51): FrameGeometry {
  const cols = FRAME_WIDTH / blockSize;
  const rows = FRAME_HEIGHT / blockSize;
  const innerCols = cols - 2;
  const innerRows = rows - 2;
  const totalInnerBytes = Math.floor((innerCols * innerRows) / 8);
  const availForPayload = totalInnerBytes - HEADER_ENCODED_LEN;
  const rsK = RS_NSIZE - rsNsym;
  const rsBlocksPerFrame = Math.floor(availForPayload / RS_NSIZE);
  const payloadCapacity = rsBlocksPerFrame * rsK;

  return {
    blockSize,
    rsNsym,
    cols,
    rows,
    innerCols,
    innerRows,
    totalInnerBytes,
    rsK,
    rsBlocksPerFrame,
    payloadCapacity,
  };
}

// ---------- IEEE 802.3 CRC32 (matches Python zlib.crc32) ----------
const CRC32_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC32_TABLE[i] = c >>> 0;
}

export function crc32(data: Uint8Array, start = 0, end = data.length): number {
  let crc = 0xffffffff;
  for (let i = start; i < end; i++) {
    crc = CRC32_TABLE[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

// ---------- Deterministic xorshift32 byte mask (matches Python prng_mask) ----------
export function prngMask(length: number, seed: number): Uint8Array {
  let s = ((seed ^ 0x9e3779b9) >>> 0);
  if (s === 0) s = 0x6d2b79f5;

  const out = new Uint8Array(length);
  let i = 0;
  while (i < length) {
    s = (s ^ ((s << 13) >>> 0)) >>> 0;
    s = (s ^ (s >>> 17)) >>> 0;
    s = (s ^ ((s << 5) >>> 0)) >>> 0;
    // Little-endian uint32 bytes (matches numpy uint32.view(uint8) on x86/ARM LE)
    out[i++] = s & 0xff;
    if (i < length) out[i++] = (s >>> 8) & 0xff;
    if (i < length) out[i++] = (s >>> 16) & 0xff;
    if (i < length) out[i++] = (s >>> 24) & 0xff;
  }
  return out;
}

// ---------- GF(2^8) Arithmetic (prim = 0x11d, generator = 2, fcr = 0) ----------
const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
{
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) {
      x ^= 0x11d;
    }
  }
  for (let i = 255; i < 512; i++) {
    GF_EXP[i] = GF_EXP[i - 255];
  }
}

function gfMul(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function gfDiv(a: number, b: number): number {
  if (a === 0) return 0;
  if (b === 0) throw new Error("GF division by zero");
  return GF_EXP[(GF_LOG[a] + 255 - GF_LOG[b]) % 255];
}

function gfInv(a: number): number {
  return GF_EXP[255 - GF_LOG[a]];
}

/**
 * Reed-Solomon decoder matching reedsolo.RSCodec(nsym, nsize=255, fcr=0, prim=0x11d, generator=2).
 * Works on any shortened or full codeword of length n <= 255 with nsym parity bytes.
 */
export function rsDecode(
  codeword: Uint8Array,
  nsym: number
): { message: Uint8Array; correctedBytes: number } | null {
  const n = codeword.length;
  const k = n - nsym;
  if (k <= 0 || n > 255) return null;

  // 1. Compute syndromes S_0 .. S_{nsym-1}
  const synd = new Uint8Array(nsym);
  let hasError = false;
  for (let j = 0; j < nsym; j++) {
    const root = GF_EXP[j]; // alpha^(fcr + j), fcr = 0
    let s = 0;
    for (let i = 0; i < n; i++) {
      s = gfMul(s, root) ^ codeword[i];
    }
    synd[j] = s;
    if (s !== 0) hasError = true;
  }

  if (!hasError) {
    return { message: codeword.slice(0, k), correctedBytes: 0 };
  }

  // 2. Berlekamp-Massey algorithm to find error locator polynomial Lambda(x)
  let C = new Uint8Array(nsym + 1);
  let B = new Uint8Array(nsym + 1);
  C[0] = 1;
  B[0] = 1;
  let L = 0;
  let m = 1;
  let b = 1;

  for (let r = 0; r < nsym; r++) {
    // Discrepancy d = S_r + sum_{i=1..L} C[i] * S_{r-i}
    let d = synd[r];
    for (let i = 1; i <= L; i++) {
      d ^= gfMul(C[i], synd[r - i]);
    }

    if (d === 0) {
      m++;
    } else {
      const T = C.slice();
      const coef = gfDiv(d, b);
      for (let i = 0; i <= nsym - m; i++) {
        if (B[i] !== 0) {
          C[i + m] ^= gfMul(coef, B[i]);
        }
      }
      if (2 * L <= r) {
        L = r + 1 - L;
        B = T;
        b = d;
        m = 1;
      } else {
        m++;
      }
    }
  }

  const maxErrors = Math.floor(nsym / 2);
  if (L === 0 || L > maxErrors) {
    return null;
  }

  // 3. Chien search for roots X_l^{-1} of Lambda(x)
  // For byte index p (0..n-1 from left), power is pow = n - 1 - p, X = alpha^pow, X^-1 = alpha^(255 - pow)
  const errPos: number[] = [];
  const errX: number[] = [];
  const errXInv: number[] = [];

  for (let pow = 0; pow < n; pow++) {
    const xInv = pow === 0 ? 1 : GF_EXP[255 - pow];
    let evalVal = C[0];
    let xPow = 1;
    for (let i = 1; i <= L; i++) {
      xPow = gfMul(xPow, xInv);
      evalVal ^= gfMul(C[i], xPow);
    }
    if (evalVal === 0) {
      errPos.push(n - 1 - pow);
      errX.push(GF_EXP[pow]);
      errXInv.push(xInv);
    }
  }

  if (errPos.length !== L) {
    return null;
  }

  // 4. Error evaluator polynomial Omega(x) = (S(x) * Lambda(x)) mod x^nsym
  const omega = new Uint8Array(nsym);
  for (let i = 0; i < nsym; i++) {
    let val = 0;
    for (let j = 0; j <= L && j <= i; j++) {
      val ^= gfMul(C[j], synd[i - j]);
    }
    omega[i] = val;
  }

  // 5. Forney algorithm (fcr = 0): e_l = X_l * Omega(X_l^-1) / Lambda'(X_l^-1)
  const corrected = codeword.slice();
  for (let idx = 0; idx < L; idx++) {
    const x = errX[idx];
    const xInv = errXInv[idx];

    // Evaluate Omega(xInv)
    let num = 0;
    let xPow = 1;
    for (let i = 0; i < nsym; i++) {
      num ^= gfMul(omega[i], xPow);
      xPow = gfMul(xPow, xInv);
    }

    // Evaluate formal derivative Lambda'(xInv) = sum_{odd i} C[i] * xInv^(i-1)
    let den = 0;
    let xSq = gfMul(xInv, xInv);
    let evenPow = 1;
    for (let i = 1; i <= L; i += 2) {
      den ^= gfMul(C[i], evenPow);
      evenPow = gfMul(evenPow, xSq);
    }

    if (den === 0) {
      return null;
    }

    const mag = gfMul(x, gfDiv(num, den));
    corrected[errPos[idx]] ^= mag;
  }

  // 6. Verify syndromes are all zero after correction
  for (let j = 0; j < nsym; j++) {
    const root = GF_EXP[j];
    let s = 0;
    for (let i = 0; i < n; i++) {
      s = gfMul(s, root) ^ corrected[i];
    }
    if (s !== 0) {
      return null;
    }
  }

  return { message: corrected.slice(0, k), correctedBytes: L };
}

// ---------- Luma Frame Decoder (handles NV12 & I420 plane 0 with stride) ----------
export class FrameDecoder {
  public readonly geo: FrameGeometry;
  private readonly hdrMask: Uint8Array;
  private readonly blockMeans: Float32Array;
  private readonly frameBytes: Uint8Array;
  private readonly borderBlack: number[] = [];
  private readonly borderWhite: number[] = [];

  constructor(blockSize = 8, rsNsym = 51) {
    this.geo = getGeometry(blockSize, rsNsym);
    this.hdrMask = prngMask(HEADER_ENCODED_LEN, 0x5a5a5a5a);
    this.blockMeans = new Float32Array(this.geo.rows * this.geo.cols);
    this.frameBytes = new Uint8Array(this.geo.totalInnerBytes);
  }

  public decodeLumaPlane(yPlane: Uint8Array, stride: number): DecodedFrameResult {
    const { blockSize: b, rows, cols, innerRows, innerCols, totalInnerBytes, rsNsym, rsBlocksPerFrame, rsK } =
      this.geo;
    // Sample inner 2x2 center core (far from H.264 macroblock edges, 4x faster memory reads)
    const c0 = (b >> 1) - 1;
    const c1 = c0 + 1;

    this.borderBlack.length = 0;
    this.borderWhite.length = 0;

    // Compute center-core luma mean for every block using row stride
    for (let r = 0; r < rows; r++) {
      const row0 = (r * b + c0) * stride;
      const row1 = (r * b + c1) * stride;
      const isBorderRow = r === 0 || r === rows - 1;
      const rowOut = r * cols;
      for (let c = 0; c < cols; c++) {
        const bx = c * b;
        const mean =
          (yPlane[row0 + bx + c0] +
            yPlane[row0 + bx + c1] +
            yPlane[row1 + bx + c0] +
            yPlane[row1 + bx + c1]) *
          0.25;
        this.blockMeans[rowOut + c] = mean;

        if (isBorderRow || c === 0 || c === cols - 1) {
          if (((r + c) & 1) === 0) {
            this.borderBlack.push(mean);
          } else {
            this.borderWhite.push(mean);
          }
        }
      }
    }

    // Dynamic luma threshold from border checkerboard medians
    this.borderBlack.sort((a, bVal) => a - bVal);
    this.borderWhite.sort((a, bVal) => a - bVal);
    const yLow = this.borderBlack[this.borderBlack.length >> 1];
    const yHigh = this.borderWhite[this.borderWhite.length >> 1];
    if (yHigh - yLow < 40) {
      return { header: null, payload: null, rsCorrectedBytes: 0 };
    }
    const threshold = 0.5 * (yLow + yHigh);

    // Pack inner bits MSB-first into frameBytes
    let byteIdx = 0;
    let curByte = 0;
    let bitCount = 0;
    for (let r = 1; r <= innerRows && byteIdx < totalInnerBytes; r++) {
      const rowOffset = r * cols;
      for (let c = 1; c <= innerCols && byteIdx < totalInnerBytes; c++) {
        const bit = this.blockMeans[rowOffset + c] >= threshold ? 1 : 0;
        curByte = (curByte << 1) | bit;
        bitCount++;
        if (bitCount === 8) {
          this.frameBytes[byteIdx++] = curByte;
          curByte = 0;
          bitCount = 0;
        }
      }
    }

    return this.decodePackedFrameBytes(this.frameBytes);
  }

  public decodePackedFrameBytes(frameBytes: Uint8Array): DecodedFrameResult {
    const { totalInnerBytes, rsNsym, rsBlocksPerFrame, rsK } = this.geo;

    // 1. Descramble & decode 48-byte header (fast-path CRC check before RS decode)
    const encHeader = new Uint8Array(HEADER_ENCODED_LEN);
    for (let i = 0; i < HEADER_ENCODED_LEN; i++) {
      encHeader[i] = frameBytes[i] ^ this.hdrMask[i];
    }

    let totalCorrected = 0;
    let hdr: Uint8Array;
    const rawView = new DataView(encHeader.buffer, encHeader.byteOffset, HEADER_RAW_LEN);
    if (
      encHeader[0] === 0x58 &&
      encHeader[1] === 0x4c &&
      encHeader[2] === 0x4c &&
      encHeader[3] === 0x4d &&
      encHeader[4] === PROTOCOL_VERSION &&
      crc32(encHeader, 0, 28) === rawView.getUint32(28, true)
    ) {
      hdr = encHeader.subarray(0, HEADER_RAW_LEN);
    } else {
      const hdrRes = rsDecode(encHeader, HEADER_RS_NSYM);
      if (!hdrRes || hdrRes.message.length !== HEADER_RAW_LEN) {
        return { header: null, payload: null, rsCorrectedBytes: 0 };
      }
      totalCorrected += hdrRes.correctedBytes;
      hdr = hdrRes.message;
      if (hdr[0] !== 0x58 || hdr[1] !== 0x4c || hdr[2] !== 0x4c || hdr[3] !== 0x4d) {
        return { header: null, payload: null, rsCorrectedBytes: totalCorrected };
      }
      const viewCheck = new DataView(hdr.buffer, hdr.byteOffset, hdr.byteLength);
      if (hdr[4] !== PROTOCOL_VERSION || crc32(hdr, 0, 28) !== viewCheck.getUint32(28, true)) {
        return { header: null, payload: null, rsCorrectedBytes: totalCorrected };
      }
    }

    const version = hdr[4];
    const hdrBlockSize = hdr[5];
    const hdrRsNsym = hdr[6];
    const flags = hdr[7];

    const view = new DataView(hdr.buffer, hdr.byteOffset, hdr.byteLength);
    const shardId = view.getUint32(8, true);
    const frameIndex = view.getUint32(12, true);
    const totalFrames = view.getUint32(16, true);
    const payloadLen = view.getUint32(20, true);
    const payloadCrc = view.getUint32(24, true);

    if (payloadLen > this.geo.payloadCapacity) {
      return { header: null, payload: null, rsCorrectedBytes: totalCorrected };
    }

    const header: FrameHeader = {
      version,
      blockSize: hdrBlockSize,
      rsNsym: hdrRsNsym,
      flags,
      shardId,
      frameIndex,
      totalFrames,
      payloadLen,
      payloadCrc,
    };

    // 2. Descramble payload & fast-path CRC32 verification before invoking RS error correction
    const payLenTotal = totalInnerBytes - HEADER_ENCODED_LEN;
    const seed = (Math.imul(shardId, 1000003) ^ frameIndex) >>> 0;
    const payMask = prngMask(payLenTotal, seed);

    const payloadPadded = new Uint8Array(rsBlocksPerFrame * rsK);
    for (let blk = 0; blk < rsBlocksPerFrame; blk++) {
      const dstBase = blk * rsK;
      for (let j = 0; j < rsK; j++) {
        const interIdx = j * rsBlocksPerFrame + blk;
        payloadPadded[dstBase + j] =
          frameBytes[HEADER_ENCODED_LEN + interIdx] ^ payMask[interIdx];
      }
    }

    const fastPayload = payloadPadded.subarray(0, payloadLen);
    if (crc32(fastPayload) === payloadCrc) {
      return { header, payload: fastPayload.slice(), rsCorrectedBytes: totalCorrected };
    }

    // Slow path: bit error detected -> run full Reed-Solomon GF(256) repair on all codewords
    const cw = new Uint8Array(RS_NSIZE);
    for (let blk = 0; blk < rsBlocksPerFrame; blk++) {
      for (let j = 0; j < RS_NSIZE; j++) {
        const interIdx = j * rsBlocksPerFrame + blk;
        cw[j] = frameBytes[HEADER_ENCODED_LEN + interIdx] ^ payMask[interIdx];
      }
      const res = rsDecode(cw, rsNsym);
      if (!res) {
        return { header, payload: null, rsCorrectedBytes: totalCorrected };
      }
      totalCorrected += res.correctedBytes;
      payloadPadded.set(res.message, blk * rsK);
    }

    const payload = payloadPadded.slice(0, payloadLen);
    if (crc32(payload) !== payloadCrc) {
      return { header, payload: null, rsCorrectedBytes: totalCorrected };
    }

    return { header, payload, rsCorrectedBytes: totalCorrected };
  }
}

export async function sha256Hex(data: Uint8Array | ArrayBuffer): Promise<string> {
  const buf = data instanceof Uint8Array ? data : new Uint8Array(data);
  const digest = await crypto.subtle.digest("SHA-256", buf as BufferSource);
  const bytes = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}
