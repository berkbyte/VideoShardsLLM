"""
X-Native Local LLM — H.264-Resilient Video-Shard Protocol

Shared constants, frame layout, luma block encoding/decoding, byte-interleaved
Reed-Solomon FEC, and 32-byte RS-protected frame headers.

Must stay 100% bit-compatible with web/src/lib/protocol.ts.
"""

from __future__ import annotations

import shutil
import struct
import zlib
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from reedsolo import RSCodec, ReedSolomonError

# Video frame dimensions (1080p)
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080

# Limited-range YUV 4:2:0 Luma levels (avoids TV-range clipping during H.264 transcode)
LUMA_BLACK = 16
LUMA_WHITE = 235

# Header specification
MAGIC = b"XLLM"
PROTOCOL_VERSION = 1
HEADER_RAW_LEN = 32
HEADER_RS_NSYM = 16
HEADER_ENCODED_LEN = HEADER_RAW_LEN + HEADER_RS_NSYM  # 48 bytes
HEADER_STRUCT = struct.Struct("<4sBBBBIIIIII")
assert HEADER_STRUCT.size == HEADER_RAW_LEN

# Reed-Solomon parameters (standard GF(2^8), prim=0x11d, fcr=0, generator=2)
RS_PRIM = 0x11D
RS_FCR = 0
RS_GENERATOR = 2
RS_NSIZE = 255
DEFAULT_RS_NSYM = 51  # 204 data + 51 parity = 255 (exact 25% redundancy)
DEFAULT_BLOCK_SIZE = 8


@dataclass(frozen=True)
class FrameGeometry:
    block_size: int
    rs_nsym: int
    cols: int
    rows: int
    inner_cols: int
    inner_rows: int
    total_inner_bytes: int
    rs_k: int
    rs_blocks_per_frame: int
    payload_capacity: int


def get_geometry(block_size: int = DEFAULT_BLOCK_SIZE, rs_nsym: int = DEFAULT_RS_NSYM) -> FrameGeometry:
    if FRAME_WIDTH % block_size != 0 or FRAME_HEIGHT % block_size != 0:
        raise ValueError(f"block_size={block_size} must divide {FRAME_WIDTH}x{FRAME_HEIGHT}")
    if not (2 <= rs_nsym <= 128):
        raise ValueError(f"rs_nsym={rs_nsym} out of supported range [2, 128]")

    cols = FRAME_WIDTH // block_size
    rows = FRAME_HEIGHT // block_size
    inner_cols = cols - 2
    inner_rows = rows - 2
    total_inner_bits = inner_cols * inner_rows
    total_inner_bytes = total_inner_bits // 8

    avail_for_payload = total_inner_bytes - HEADER_ENCODED_LEN
    rs_k = RS_NSIZE - rs_nsym
    rs_blocks_per_frame = avail_for_payload // RS_NSIZE
    payload_capacity = rs_blocks_per_frame * rs_k

    return FrameGeometry(
        block_size=block_size,
        rs_nsym=rs_nsym,
        cols=cols,
        rows=rows,
        inner_cols=inner_cols,
        inner_rows=inner_rows,
        total_inner_bytes=total_inner_bytes,
        rs_k=rs_k,
        rs_blocks_per_frame=rs_blocks_per_frame,
        payload_capacity=payload_capacity,
    )


def find_ffmpeg() -> str:
    """Locate ffmpeg executable on PATH or via imageio-ffmpeg."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg not found on PATH and imageio-ffmpeg is unavailable."
        ) from exc


def prng_mask(length: int, seed: int) -> np.ndarray:
    """Deterministic xorshift32 byte mask (must match TypeScript implementation)."""
    state = (seed ^ 0x9E3779B9) & 0xFFFFFFFF
    if state == 0:
        state = 0x6D2B79F5
    out = np.empty(length, dtype=np.uint8)
    # Generate 4 bytes per step
    n_words = (length + 3) // 4
    words = np.empty(n_words, dtype=np.uint32)
    s = state
    for i in range(n_words):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= (s >> 17) & 0xFFFFFFFF
        s ^= (s << 5) & 0xFFFFFFFF
        words[i] = s
    raw = words.view(np.uint8)
    out[:] = raw[:length]
    return out


class FrameCodec:
    """Encodes raw shard chunks into 1080p Y-plane frames and decodes them back."""

    def __init__(self, block_size: int = DEFAULT_BLOCK_SIZE, rs_nsym: int = DEFAULT_RS_NSYM):
        self.geo = get_geometry(block_size, rs_nsym)
        self.header_rs = RSCodec(
            HEADER_RS_NSYM,
            nsize=RS_NSIZE,
            fcr=RS_FCR,
            prim=RS_PRIM,
            generator=RS_GENERATOR,
        )
        self.payload_rs = RSCodec(
            rs_nsym,
            nsize=RS_NSIZE,
            fcr=RS_FCR,
            prim=RS_PRIM,
            generator=RS_GENERATOR,
        )
        # Precompute GF(2^8) multiplication table for fast vectorized NumPy RS encoding
        # Matches reedsolo.RSCodec(nsym, nsize=255, fcr=0, prim=0x11d, generator=2) bit-for-bit
        gf_exp = np.empty(512, dtype=np.uint8)
        gf_log = np.zeros(256, dtype=np.int32)
        x = 1
        for i in range(255):
            gf_exp[i] = x
            gf_log[x] = i
            x <<= 1
            if x & 0x100:
                x ^= RS_PRIM
        gf_exp[255:] = gf_exp[:257]

        # Generator polynomial g(x) = prod_{i=0..nsym-1} (x - alpha^i)
        gen = [1]
        for i in range(rs_nsym):
            root = int(gf_exp[i])
            new_gen = [0] * (len(gen) + 1)
            for j, c in enumerate(gen):
                new_gen[j] ^= c
                if c != 0:
                    new_gen[j + 1] ^= int(gf_exp[(int(gf_log[c]) + i) % 255])
            gen = new_gen
        # gen has length rs_nsym + 1 with gen[0] == 1; store gen[1:]
        gen_tail = np.array(gen[1:], dtype=np.uint8)
        # Precompute (256, rs_nsym) lookup table: table[fb, j] = gf_mul(fb, gen_tail[j])
        self._rs_mul_table = np.zeros((256, rs_nsym), dtype=np.uint8)
        for fb in range(1, 256):
            log_fb = int(gf_log[fb])
            for j in range(rs_nsym):
                g = int(gen_tail[j])
                if g != 0:
                    self._rs_mul_table[fb, j] = gf_exp[(log_fb + int(gf_log[g])) % 255]

        # Precompute checkerboard calibration border grid
        self._border_grid = np.zeros((self.geo.rows, self.geo.cols), dtype=np.uint8)
        for r in range(self.geo.rows):
            for c in range(self.geo.cols):
                if r == 0 or r == self.geo.rows - 1 or c == 0 or c == self.geo.cols - 1:
                    self._border_grid[r, c] = (r + c) & 1

        # Precompute static mask for border pixels
        self._border_black_coords = []
        self._border_white_coords = []
        for r in range(self.geo.rows):
            for c in range(self.geo.cols):
                if r == 0 or r == self.geo.rows - 1 or c == 0 or c == self.geo.cols - 1:
                    if ((r + c) & 1) == 0:
                        self._border_black_coords.append((r, c))
                    else:
                        self._border_white_coords.append((r, c))

    def pack_header(
        self,
        shard_id: int,
        frame_index: int,
        total_frames: int,
        payload: bytes,
        flags: int = 0,
    ) -> bytes:
        payload_crc = zlib.crc32(payload) & 0xFFFFFFFF
        prefix = struct.pack(
            "<4sBBBBIIIII",
            MAGIC,
            PROTOCOL_VERSION,
            self.geo.block_size,
            self.geo.rs_nsym,
            flags,
            shard_id,
            frame_index,
            total_frames,
            len(payload),
            payload_crc,
        )
        header_crc = zlib.crc32(prefix) & 0xFFFFFFFF
        raw_header = prefix + struct.pack("<I", header_crc)
        assert len(raw_header) == HEADER_RAW_LEN
        return bytes(self.header_rs.encode(raw_header))

    def encode_frame_y_plane(
        self,
        shard_id: int,
        frame_index: int,
        total_frames: int,
        payload: bytes,
    ) -> np.ndarray:
        """Return a (1080, 1920) uint8 Luma plane for the given payload chunk."""
        geo = self.geo
        if len(payload) > geo.payload_capacity:
            raise ValueError(
                f"Payload {len(payload)} exceeds frame capacity {geo.payload_capacity}"
            )

        # 1. RS-encoded header (48 bytes)
        enc_header = self.pack_header(shard_id, frame_index, total_frames, payload)

        # 2. Pad payload to full capacity, split into RS codewords, encode & byte-interleave
        padded = payload + b"\x00" * (geo.payload_capacity - len(payload))
        n_blocks = geo.rs_blocks_per_frame
        rs_k = geo.rs_k
        rs_nsym = geo.rs_nsym

        # Fast vectorized GF(2^8) LFSR Reed-Solomon encoding across all n_blocks simultaneously
        msg_mat = np.frombuffer(padded, dtype=np.uint8).reshape((n_blocks, rs_k))
        rem = np.zeros((n_blocks, rs_nsym), dtype=np.uint8)
        mul_tbl = self._rs_mul_table
        for col in range(rs_k):
            fb = msg_mat[:, col] ^ rem[:, 0]
            rem[:, :-1] = rem[:, 1:]
            rem[:, -1] = 0
            rem ^= mul_tbl[fb]

        codewords = np.concatenate((msg_mat, rem), axis=1)  # shape: (n_blocks, 255)

        # Interleave across blocks so localized spatial artifacts spread across all codewords
        interleaved = codewords.T.reshape(-1)  # shape: (255 * n_blocks,)

        # 3. Assemble inner frame buffer and apply deterministic PRNG XOR scrambler
        #    (keeps luma balanced 50/50 and avoids flat all-zero H.264 regions)
        frame_bytes = np.zeros(geo.total_inner_bytes, dtype=np.uint8)
        frame_bytes[:HEADER_ENCODED_LEN] = np.frombuffer(enc_header, dtype=np.uint8)
        payload_end = HEADER_ENCODED_LEN + interleaved.size
        frame_bytes[HEADER_ENCODED_LEN:payload_end] = interleaved

        # Scramble everything after header? Wait: scramble header with fixed seed 0x5A5A5A5A
        # and payload with (shard_id << 16) ^ frame_index so header can be decoded without knowing frame_index!
        hdr_mask = prng_mask(HEADER_ENCODED_LEN, 0x5A5A5A5A)
        frame_bytes[:HEADER_ENCODED_LEN] ^= hdr_mask

        pay_mask = prng_mask(geo.total_inner_bytes - HEADER_ENCODED_LEN, (shard_id * 1000003) ^ frame_index)
        frame_bytes[HEADER_ENCODED_LEN:] ^= pay_mask

        # 4. Unpack bytes MSB-first to bits and map onto inner grid
        bits = np.unpackbits(frame_bytes, bitorder="big")
        inner_bits = np.zeros(geo.inner_rows * geo.inner_cols, dtype=np.uint8)
        inner_bits[: bits.size] = bits
        inner_grid = inner_bits.reshape((geo.inner_rows, geo.inner_cols))

        # 5. Combine border + inner grid and expand to 1080x1920 Luma plane
        full_grid = self._border_grid.copy()
        full_grid[1:-1, 1:-1] = inner_grid
        luma_grid = np.where(full_grid == 1, LUMA_WHITE, LUMA_BLACK).astype(np.uint8)
        y_plane = np.repeat(np.repeat(luma_grid, geo.block_size, axis=0), geo.block_size, axis=1)
        return y_plane

    def decode_frame_y_plane(
        self, y_plane: np.ndarray
    ) -> Tuple[Optional[dict], Optional[bytes], int]:
        """
        Decode a (1080, 1920) uint8 Luma plane.
        Returns (header_dict, payload_bytes, rs_corrected_bytes).
        Returns (None, None, 0) if the frame header cannot be recovered.
        """
        geo = self.geo
        b = geo.block_size
        # Sample the inner core of each block to avoid H.264 deblocking edge bleed
        margin = max(1, b // 4)
        # Reshape (rows, b, cols, b) and slice inner core
        blocks = y_plane.reshape(geo.rows, b, geo.cols, b)[:, margin : b - margin, :, margin : b - margin]
        means = blocks.mean(axis=(1, 3))  # shape: (rows, cols)

        # Dynamic luma threshold from checkerboard border
        black_vals = [means[r, c] for r, c in self._border_black_coords]
        white_vals = [means[r, c] for r, c in self._border_white_coords]
        y_low = float(np.median(black_vals))
        y_high = float(np.median(white_vals))
        if y_high - y_low < 40.0:
            return None, None, 0
        threshold = 0.5 * (y_low + y_high)

        inner_means = means[1:-1, 1:-1]
        inner_bits = (inner_means >= threshold).astype(np.uint8).reshape(-1)
        usable_bits = inner_bits[: geo.total_inner_bytes * 8]
        frame_bytes = np.packbits(usable_bits, bitorder="big")

        # 1. Descramble and RS-decode header
        hdr_mask = prng_mask(HEADER_ENCODED_LEN, 0x5A5A5A5A)
        enc_header = bytes(frame_bytes[:HEADER_ENCODED_LEN] ^ hdr_mask)
        corrected_bytes = 0
        try:
            dec_hdr, _, errata_pos = self.header_rs.decode(enc_header)
            corrected_bytes += len(errata_pos)
        except ReedSolomonError:
            return None, None, 0

        if len(dec_hdr) != HEADER_RAW_LEN:
            return None, None, 0

        (
            magic,
            version,
            block_size,
            rs_nsym,
            flags,
            shard_id,
            frame_index,
            total_frames,
            payload_len,
            payload_crc,
            header_crc,
        ) = HEADER_STRUCT.unpack(dec_hdr)

        if magic != MAGIC or version != PROTOCOL_VERSION:
            return None, None, 0
        if (zlib.crc32(dec_hdr[:28]) & 0xFFFFFFFF) != header_crc:
            return None, None, 0
        if payload_len > geo.payload_capacity:
            return None, None, 0

        header = {
            "version": version,
            "block_size": block_size,
            "rs_nsym": rs_nsym,
            "flags": flags,
            "shard_id": shard_id,
            "frame_index": frame_index,
            "total_frames": total_frames,
            "payload_len": payload_len,
            "payload_crc": payload_crc,
        }

        # 2. Descramble payload area and de-interleave RS codewords
        pay_mask = prng_mask(
            geo.total_inner_bytes - HEADER_ENCODED_LEN,
            (shard_id * 1000003) ^ frame_index,
        )
        pay_region = frame_bytes[HEADER_ENCODED_LEN:] ^ pay_mask
        n_blocks = geo.rs_blocks_per_frame
        interleaved = pay_region[: n_blocks * RS_NSIZE]
        codewords = interleaved.reshape((RS_NSIZE, n_blocks)).T

        decoded_chunks = []
        for i in range(n_blocks):
            try:
                dec_msg, _, errata_pos = self.payload_rs.decode(bytes(codewords[i]))
                corrected_bytes += len(errata_pos)
                decoded_chunks.append(bytes(dec_msg))
            except ReedSolomonError:
                return header, None, corrected_bytes

        raw_padded = b"".join(decoded_chunks)
        payload = raw_padded[:payload_len]
        if (zlib.crc32(payload) & 0xFFFFFFFF) != payload_crc:
            return header, None, corrected_bytes

        return header, payload, corrected_bytes
