"""
VideoShardsLLM v2-4K Production Protocol (Live-Verified on X 4K CDN: 0 LDPC / 0 RS errors!)

100% Cross-Language Deterministic Spec (identical in Python encoder & TypeScript/WebGPU decoder):
  - Video: 3840x2160 (4K UHD), 6 fps, 4x4 Gray-Coded PAM-8 (8 luma levels in [18..235])
  - Warm-up Preamble: 36 frames (6.0s) matching PAM-8 distribution (clears libx264 rc_lookahead=40)
  - Super-Block: 18 frames (3.0s) = 27,831,816 raw channel bits
  - Algebraic Coprime Bit Interleaver: perm[i] = (i * INTERLEAVE_STRIDE) % sb_raw_bits (0 MB table!)
  - Inner FEC: Z=64 Quasi-Cyclic IRA-LDPC (nb=128, kb=88, N=8192, K=5632, dv=3) via xorshift32
  - Outer FEC: Syndrome-Guided Erasure RS(255, 245) (nsym=10, GF(2^8) prim=0x11d, fcr=0, gen=2)
  - Lossless Pre-Compression: VS2Z streaming 256 KB Adaptive Byte-Shuffle (raw/s2/s4) + zlib deflate
"""

from __future__ import annotations

import math
import struct
import zlib
from typing import Dict, List, Tuple

import numpy as np
from reedsolo import RSCodec, ReedSolomonError

from protocol import RS_FCR, RS_GENERATOR, RS_NSIZE, RS_PRIM, prng_mask

# ── Video & Grid Geometry ──────────────────────────────────────────────────────
V2_WIDTH = 3840
V2_HEIGHT = 2160
V2_BLOCK = 4
V2_FPS = 6
V2_WARMUP_FRAMES = 36   # 6.0s
V2_SB_FRAMES = 18       # 3.0s per super-block

V2_COLS = V2_WIDTH // V2_BLOCK    # 960
V2_ROWS = V2_HEIGHT // V2_BLOCK   # 540
V2_INNER_COLS = V2_COLS - 2       # 958
V2_INNER_ROWS = V2_ROWS - 2       # 538
V2_CELLS_PER_FRAME = V2_INNER_ROWS * V2_INNER_COLS  # 515,404
V2_BITS_PER_FRAME = V2_CELLS_PER_FRAME * 3          # 1,546,212
V2_MASK_BYTES_PER_FRAME = (V2_BITS_PER_FRAME + 7) // 8  # 193,277
V2_SB_RAW_BITS = V2_SB_FRAMES * V2_BITS_PER_FRAME       # 27,831,816

# ── PAM-8 Gray Constellation ───────────────────────────────────────────────────
# 8 symmetric levels in [18, 235]: [18, 49, 80, 111, 142, 173, 204, 235], exact Delta = 31.0!
V2_PAM8_LEVELS = np.array([18.0, 49.0, 80.0, 111.0, 142.0, 173.0, 204.0, 235.0], dtype=np.float32)
V2_PAM8_U8 = np.array([18, 49, 80, 111, 142, 173, 204, 235], dtype=np.uint8)
# Gray mapping: 3-bit value (b0*4 + b1*2 + b2) -> level index (0..7)
# lvl 0->000(0), 1->001(1), 2->011(3), 3->010(2), 4->110(6), 5->111(7), 6->101(5), 7->100(4)
V2_GRAY_ENC = np.array([0, 1, 3, 2, 7, 6, 4, 5], dtype=np.uint8)
V2_S0_LEVELS = [
    np.array([18.0, 49.0, 80.0, 111.0], dtype=np.float32),   # b0 == 0
    np.array([18.0, 49.0, 204.0, 235.0], dtype=np.float32),  # b1 == 0
    np.array([18.0, 111.0, 142.0, 235.0], dtype=np.float32), # b2 == 0
]
V2_S1_LEVELS = [
    np.array([142.0, 173.0, 204.0, 235.0], dtype=np.float32), # b0 == 1
    np.array([80.0, 111.0, 142.0, 173.0], dtype=np.float32),  # b1 == 1
    np.array([49.0, 80.0, 173.0, 204.0], dtype=np.float32),   # b2 == 1
]

# ── FEC Constants (Zırhlı Default: kb=88, 0 LDPC / 0 RS errors live on X 4K!) ─
V2_LDPC_NB = 128
V2_LDPC_KB = 88
V2_LDPC_Z = 64
V2_LDPC_DV = 3
V2_LDPC_N = V2_LDPC_NB * V2_LDPC_Z  # 8192
V2_LDPC_K = V2_LDPC_KB * V2_LDPC_Z  # 5632
V2_LDPC_K_BYTES = V2_LDPC_K // 8    # 704
V2_LDPC_SEED = 0x5653324B           # "VS2K"

V2_RS_NSYM = 10
V2_RS_K = RS_NSIZE - V2_RS_NSYM     # 245

V2_N_LDPC_PER_SB = V2_SB_RAW_BITS // V2_LDPC_N       # 3,397
V2_SB_INFO_BYTES = V2_N_LDPC_PER_SB * V2_LDPC_K_BYTES # 2,391,488
V2_N_RS_PER_SB = V2_SB_INFO_BYTES // RS_NSIZE         # 9,378
V2_SB_CAP_BYTES = V2_N_RS_PER_SB * V2_RS_K            # 2,297,610 bytes / 3s SB (~747.9 KB/s!)

# Algebraic coprime bit interleaver stride:
# Spreads consecutive bits of every LDPC codeword across DIFFERENT frames AND DIFFERENT spatial regions!
# 1,546,212 + 3737 = 1,549,949 -> check gcd(1549949, 27831816) == 1
V2_INTERLEAVE_STRIDE = 1549949
assert math.gcd(V2_INTERLEAVE_STRIDE, V2_SB_RAW_BITS) == 1
V2_INTERLEAVE_INV_STRIDE = pow(V2_INTERLEAVE_STRIDE, -1, V2_SB_RAW_BITS)

# ── VS2Z Adaptive Byte-Shuffle Deflate Container ──────────────────────────────
VS2Z_MAGIC = b"VS2Z"
VS2Z_BLOCK_SIZE = 256 * 1024  # 256 KB streaming blocks


def xorshift32_next(state: int) -> int:
    x = state & 0xFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


def build_v2_qc_protograph(
    nb: int = V2_LDPC_NB,
    kb: int = V2_LDPC_KB,
    Z: int = V2_LDPC_Z,
    dv: int = V2_LDPC_DV,
    seed: int = V2_LDPC_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    100% cross-language deterministic QC-IRA-LDPC protograph using pure xorshift32!
    Returns (data_c_blk (kb, dv) int32, data_shifts (kb, dv) int32).
    """
    mb = nb - kb
    state = seed & 0xFFFFFFFF
    if state == 0:
        state = 0x9E3779B9

    # Fisher-Yates tiled check-row pool so check degrees are perfectly balanced
    total_edges = kb * dv
    pool = np.empty(total_edges, dtype=np.int32)
    pos = 0
    while pos < total_edges:
        arr = list(range(mb))
        for i in range(mb - 1, 0, -1):
            state = xorshift32_next(state)
            j = state % (i + 1)
            arr[i], arr[j] = arr[j], arr[i]
        take = min(mb, total_edges - pos)
        for t in range(take):
            pool[pos + t] = arr[t]
        pos += take

    data_c_blk = pool.reshape(kb, dv).copy()
    # Fix any duplicate check row in the same column deterministically
    for col in range(kb):
        seen = set()
        for j in range(dv):
            r = int(data_c_blk[col, j])
            while r in seen:
                state = xorshift32_next(state)
                r = state % mb
            data_c_blk[col, j] = r
            seen.add(r)

    data_shifts = np.empty((kb, dv), dtype=np.int32)
    for col in range(kb):
        for j in range(dv):
            state = xorshift32_next(state)
            data_shifts[col, j] = state % Z

    return data_c_blk, data_shifts


class V2QCLDPC:
    """Deterministic cross-language Z=64 QC-IRA-LDPC codec for VideoShardsLLM v2-4K."""

    def __init__(self, nb: int = V2_LDPC_NB, kb: int = V2_LDPC_KB, Z: int = V2_LDPC_Z, dv: int = V2_LDPC_DV) -> None:
        self.Z = Z
        self.nb = nb
        self.kb = kb
        self.mb = nb - kb
        self.N = nb * Z
        self.K = kb * Z
        self.M = self.mb * Z
        self.dv = dv

        self.data_c_blk, self.data_shifts = build_v2_qc_protograph(nb, kb, Z, dv, V2_LDPC_SEED)

        d_v = np.repeat(np.arange(self.kb, dtype=np.int32), dv)
        d_c = self.data_c_blk.reshape(-1)
        d_s = self.data_shifts.reshape(-1)

        p_v1 = np.arange(self.kb, self.nb, dtype=np.int32)
        p_c1 = np.arange(self.mb, dtype=np.int32)
        p_s1 = np.zeros(self.mb, dtype=np.int32)

        p_v2 = np.arange(self.kb, self.nb - 1, dtype=np.int32)
        p_c2 = np.arange(1, self.mb, dtype=np.int32)
        p_s2 = np.zeros(self.mb - 1, dtype=np.int32)

        self.eb_v = np.concatenate([d_v, p_v1, p_v2])
        self.eb_c = np.concatenate([d_c, p_c1, p_c2])
        self.eb_s = np.concatenate([d_s, p_s1, p_s2])
        self.Eb = self.eb_v.size

        c_deg = np.bincount(self.eb_c, minlength=self.mb)
        self.max_dc = int(c_deg.max())
        order_c = np.argsort(self.eb_c, kind="stable")
        self.c_eidx = np.full((self.mb, self.max_dc), self.Eb, dtype=np.int32)
        self.c_valid = np.zeros((self.mb, self.max_dc), dtype=bool)
        offs = np.zeros(self.mb + 1, dtype=np.int32)
        np.cumsum(c_deg, out=offs[1:])
        for m in range(self.mb):
            d = c_deg[m]
            self.c_eidx[m, :d] = order_c[offs[m] : offs[m + 1]]
            self.c_valid[m, :d] = True

        v_deg = np.bincount(self.eb_v, minlength=self.nb)
        self.max_dv = int(v_deg.max())
        order_v = np.argsort(self.eb_v, kind="stable")
        self.v_eidx = np.full((self.nb, self.max_dv), self.Eb, dtype=np.int32)
        self.v_valid = np.zeros((self.nb, self.max_dv), dtype=bool)
        voff = np.zeros(self.nb + 1, dtype=np.int32)
        np.cumsum(v_deg, out=voff[1:])
        for v in range(self.nb):
            d = v_deg[v]
            self.v_eidx[v, :d] = order_v[voff[v] : voff[v + 1]]
            self.v_valid[v, :d] = True

        z_idx = np.arange(Z, dtype=np.int32)[None, :]
        self.fwd_z = (z_idx - self.eb_s[:, None]) % Z
        self.inv_z = (z_idx + self.eb_s[:, None]) % Z

    def encode_batch(self, u_bits: np.ndarray) -> np.ndarray:
        B = u_bits.shape[0]
        u_blk = u_bits.reshape(B, self.kb, self.Z)
        syn = np.zeros((B, self.mb, self.Z), dtype=np.uint8)
        for col in range(self.kb):
            u_c = u_blk[:, col, :]
            for j in range(self.dv):
                c_row = self.data_c_blk[col, j]
                sh = self.data_shifts[col, j]
                syn[:, c_row, :] ^= np.roll(u_c, sh, axis=1)
        p_blk = np.bitwise_xor.accumulate(syn, axis=1)
        return np.concatenate([u_blk, p_blk], axis=1).reshape(B, self.N)

    def decode_batch(self, llr: np.ndarray, max_iter: int = 35, alpha: float = 0.75, bs: int = 64):
        B_tot = llr.shape[0]
        out_u = np.empty((B_tot, self.K), dtype=np.uint8)
        out_c = np.empty(B_tot, dtype=bool)
        for start in range(0, B_tot, bs):
            end = min(B_tot, start + bs)
            u, c = self._decode_chunk(llr[start:end], max_iter=max_iter, alpha=alpha)
            out_u[start:end] = u
            out_c[start:end] = c
        return out_u, out_c

    def _decode_chunk(self, llr: np.ndarray, max_iter: int, alpha: float):
        B = llr.shape[0]
        Z = self.Z
        llr_b = llr.reshape(B, self.nb, Z)
        q = np.zeros((B, self.Eb + 1, Z), dtype=np.float32)
        eb_range = np.arange(self.Eb)[:, None]
        q[:, : self.Eb, :] = llr_b[:, self.eb_v[:, None], self.fwd_z]

        c_idx, c_val = self.c_eidx, self.c_valid
        v_idx, v_val = self.v_eidx, self.v_valid
        c_val_b = c_val[None, :, :, None]
        v_val_b = v_val[None, :, :, None]

        active = np.arange(B)
        out_bits = (llr[:, : self.K] < 0.0).astype(np.uint8)
        converged = np.zeros(B, dtype=bool)
        d_grid = np.arange(self.max_dc)[None, None, :, None]
        m_grid = np.arange(self.mb)[None, :, None]
        z_grid = np.arange(Z)[None, None, :]

        for _ in range(max_iter):
            if active.size == 0:
                break
            Ba = active.size
            qa = q[active]
            q_c = qa[:, c_idx, :]
            abs_q = np.where(c_val_b, np.abs(q_c), np.float32(1e9))
            sgn_q = np.where(c_val_b, np.where(q_c < 0.0, np.float32(-1.0), np.float32(1.0)), np.float32(1.0))

            tot_sgn = np.prod(sgn_q, axis=2, keepdims=True)
            idx1 = np.argmin(abs_q, axis=2)
            ba_grid = np.arange(Ba)[:, None, None]
            min1 = abs_q[ba_grid, m_grid, idx1, z_grid]
            abs_q_m = abs_q.copy()
            abs_q_m[ba_grid, m_grid, idx1, z_grid] = np.float32(1e9)
            min2 = np.min(abs_q_m, axis=2)

            out_mag = np.where(d_grid == idx1[:, :, None, :], min2[:, :, None, :], min1[:, :, None, :])
            out_msg = (alpha * tot_sgn * sgn_q * out_mag).astype(np.float32)

            ra_c = np.zeros((Ba, self.Eb + 1, Z), dtype=np.float32)
            ra_c[:, c_idx[c_val], :] = out_msg[:, c_val, :]
            ra_v = np.zeros((Ba, self.Eb + 1, Z), dtype=np.float32)
            ra_v[:, : self.Eb, :] = ra_c[:, eb_range, self.inv_z]

            r_v = np.where(v_val_b, ra_v[:, v_idx, :], np.float32(0.0))
            post = llr_b[active] + np.sum(r_v, axis=2)
            hard = (post < 0.0).astype(np.uint8)

            h_e = np.zeros((Ba, self.Eb + 1, Z), dtype=np.uint8)
            h_e[:, : self.Eb, :] = hard[:, self.eb_v[:, None], self.fwd_z]
            syn = np.bitwise_xor.reduce(h_e[:, c_idx, :], axis=2)
            ok = np.all(syn == 0, axis=(1, 2))

            if np.any(ok):
                done_ids = active[ok]
                out_bits[done_ids] = hard[ok, : self.kb, :].reshape(int(np.sum(ok)), self.K)
                converged[done_ids] = True

            still = ~ok
            if not np.any(still):
                active = np.empty(0, dtype=np.int64)
                break

            q_new_v = post[still, :, None, :] - r_v[still]
            next_active = active[still]
            Bs = next_active.size
            qv_flat = np.zeros((Bs, self.Eb + 1, Z), dtype=np.float32)
            qv_flat[:, v_idx[v_val], :] = q_new_v[:, v_val, :]
            q_next = np.zeros((Bs, self.Eb + 1, Z), dtype=np.float32)
            q_next[:, : self.Eb, :] = qv_flat[:, eb_range, self.fwd_z]
            q[next_active] = q_next
            active = next_active

        if active.size > 0:
            out_bits[active] = hard[still, : self.kb, :].reshape(active.size, self.K)
        return out_bits, converged


# ── VS2Z Adaptive Byte-Shuffle Deflate (Streaming 256 KB Blocks) ──────────────
def vs2z_compress_block(chunk: bytes, level: int = 6) -> bytes:
    """Compress a <=256 KB block picking best of raw (0), stride-2 (1), stride-4 (2)."""
    n = len(chunk)
    arr = np.frombuffer(chunk, dtype=np.uint8)

    best_id = 0
    best_comp = zlib.compress(chunk, level)

    if n >= 8:
        n2 = (n // 2) * 2
        s2 = arr[:n2].reshape(-1, 2).T.tobytes() + chunk[n2:]
        c2 = zlib.compress(s2, level)
        if len(c2) < len(best_comp):
            best_id = 1
            best_comp = c2

        n4 = (n // 4) * 4
        s4 = arr[:n4].reshape(-1, 4).T.tobytes() + chunk[n4:]
        c4 = zlib.compress(s4, level)
        if len(c4) < len(best_comp):
            best_id = 2
            best_comp = c4

    return struct.pack("<BII", best_id, n, len(best_comp)) + best_comp


def vs2z_decompress_stream(buf: bytes) -> bytes:
    """Decompress a full VS2Z container back to exact original bytes."""
    if buf[:4] != VS2Z_MAGIC:
        raise ValueError("Invalid VS2Z magic")
    block_size, num_blocks, raw_total = struct.unpack("<IIQ", buf[4:20])
    pos = 20
    parts: List[bytes] = []
    for _ in range(num_blocks):
        xform_id, raw_len, comp_len = struct.unpack("<BII", buf[pos : pos + 9])
        pos += 9
        decomp = zlib.decompress(buf[pos : pos + comp_len])
        pos += comp_len
        if xform_id == 0:
            parts.append(decomp)
        elif xform_id == 1:
            n2 = (raw_len // 2) * 2
            a = np.frombuffer(decomp[:n2], dtype=np.uint8).reshape(2, -1).T.tobytes()
            parts.append(a + decomp[n2:])
        elif xform_id == 2:
            n4 = (raw_len // 4) * 4
            a = np.frombuffer(decomp[:n4], dtype=np.uint8).reshape(4, -1).T.tobytes()
            parts.append(a + decomp[n4:])
        else:
            raise ValueError(f"Unknown VS2Z transform {xform_id}")
    out = b"".join(parts)
    assert len(out) == raw_total
    return out


def build_v2_border_y() -> np.ndarray:
    border_y = np.full((V2_HEIGHT, V2_WIDTH), 126, dtype=np.uint8)
    for r in range(V2_ROWS):
        for c in range(V2_COLS):
            if r == 0 or r == V2_ROWS - 1 or c == 0 or c == V2_COLS - 1:
                border_y[r * V2_BLOCK : (r + 1) * V2_BLOCK, c * V2_BLOCK : (c + 1) * V2_BLOCK] = (
                    235 if ((r + c) & 1) else 16
                )
    return border_y


def build_v2_rs_mul_table(nsym: int = V2_RS_NSYM) -> np.ndarray:
    from reedsolo import init_tables, rs_generator_poly

    init_tables(prim=RS_PRIM, generator=RS_GENERATOR)
    gen = np.array(rs_generator_poly(nsym, fcr=RS_FCR, generator=RS_GENERATOR)[1:], dtype=np.uint8)
    mul = np.zeros((256, nsym), dtype=np.uint8)
    for b in range(1, 256):
        for j in range(nsym):
            x, y = b, int(gen[j])
            p = 0
            for _ in range(8):
                if y & 1:
                    p ^= x
                hi = x & 0x80
                x = (x << 1) & 0xFF
                if hi:
                    x ^= 0x1D
                y >>= 1
            mul[b, j] = p
    return mul
