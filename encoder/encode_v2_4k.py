"""
VideoShardsLLM v2-4K Production Encoder & Roundtrip Verifier
Encodes an entire Hugging Face ONNX model (e.g. Qwen3-4B-Instruct-2507-ONNX) into:
  1. A streaming VS2Z Adaptive Byte-Shuffle Deflate archive (saved ~20% losslessly!)
  2. ONE SINGLE 4K (3840x2160 @ 6 fps) Zırhlı MP4 video (kb=88, 0 LDPC / 0 RS errors live on X 4K!)
  3. A v2 manifest.json with exact file offsets, SHA-256s, and codec metadata.

Usage:
  python encoder/encode_v2_4k.py --self-test
  python encoder/encode_v2_4k.py --encode-full --model-dir encoder/models/onnx-community__Qwen3-4B-Instruct-2507-ONNX
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from reedsolo import RSCodec, ReedSolomonError
from tqdm import tqdm

from protocol import RS_FCR, RS_GENERATOR, RS_NSIZE, RS_PRIM, find_ffmpeg, prng_mask
from v2_protocol import (
    V2_BITS_PER_FRAME,
    V2_BLOCK,
    V2_CELLS_PER_FRAME,
    V2_FPS,
    V2_GRAY_ENC,
    V2_HEIGHT,
    V2_INNER_COLS,
    V2_INNER_ROWS,
    V2_INTERLEAVE_INV_STRIDE,
    V2_INTERLEAVE_STRIDE,
    V2_LDPC_K_BYTES,
    V2_LDPC_KB,
    V2_LDPC_N,
    V2_LDPC_NB,
    V2_LDPC_Z,
    V2_MASK_BYTES_PER_FRAME,
    V2_N_LDPC_PER_SB,
    V2_N_RS_PER_SB,
    V2_PAM8_U8,
    V2_RS_K,
    V2_RS_NSYM,
    V2_S0_LEVELS,
    V2_S1_LEVELS,
    V2_SB_CAP_BYTES,
    V2_SB_FRAMES,
    V2_SB_INFO_BYTES,
    V2_SB_RAW_BITS,
    V2_WARMUP_FRAMES,
    V2_WIDTH,
    VS2Z_BLOCK_SIZE,
    VS2Z_MAGIC,
    V2QCLDPC,
    build_v2_border_y,
    build_v2_rs_mul_table,
    vs2z_compress_block,
    vs2z_decompress_stream,
)

# Worker globals for fast multiprocessing super-block encoding
_W_QC: V2QCLDPC | None = None
_W_MUL: np.ndarray | None = None
_W_BORDER: np.ndarray | None = None
_W_UV: bytes | None = None
_W_PERM_IDX: np.ndarray | None = None


def _init_worker() -> None:
    global _W_QC, _W_MUL, _W_BORDER, _W_UV, _W_PERM_IDX
    _W_QC = V2QCLDPC()
    _W_MUL = build_v2_rs_mul_table(V2_RS_NSYM)
    _W_BORDER = build_v2_border_y()
    _W_UV = np.full((V2_WIDTH // 2) * (V2_HEIGHT // 2) * 2, 128, dtype=np.uint8).tobytes()
    # Algebraic coprime permutation: out_pos = (i * STRIDE) % SB_RAW_BITS
    # Equivalent gather index: interleaved[j] = sb_bits[(j * INV_STRIDE) % SB_RAW_BITS]
    j = np.arange(V2_SB_RAW_BITS, dtype=np.int64)
    _W_PERM_IDX = ((j * V2_INTERLEAVE_INV_STRIDE) % V2_SB_RAW_BITS).astype(np.int32)


def _encode_superblock_worker(args: Tuple[int, bytes]) -> Tuple[int, List[bytes]]:
    """Encode 1 Super-Block (18 4K YUV420p frames) in a worker process."""
    sb_idx, chunk = args
    assert _W_QC is not None and _W_MUL is not None and _W_BORDER is not None and _W_UV is not None and _W_PERM_IDX is not None

    padded = chunk + b"\x00" * (V2_SB_CAP_BYTES - len(chunk))
    msg_mat = np.frombuffer(padded, dtype=np.uint8).reshape((V2_N_RS_PER_SB, V2_RS_K))
    rem = np.zeros((V2_N_RS_PER_SB, V2_RS_NSYM), dtype=np.uint8)
    for col in range(V2_RS_K):
        fb = msg_mat[:, col] ^ rem[:, 0]
        rem[:, :-1] = rem[:, 1:]
        rem[:, -1] = 0
        rem ^= _W_MUL[fb]

    rs_bytes = np.concatenate((msg_mat, rem), axis=1).T.reshape(-1)
    info_buf = np.zeros(V2_SB_INFO_BYTES, dtype=np.uint8)
    info_buf[: rs_bytes.size] = rs_bytes

    u_bits = np.unpackbits(info_buf, bitorder="big").reshape(V2_N_LDPC_PER_SB, _W_QC.K)
    cw_bits = _W_QC.encode_batch(u_bits).reshape(-1)

    sb_bits = np.zeros(V2_SB_RAW_BITS, dtype=np.uint8)
    sb_bits[: cw_bits.size] = cw_bits
    interleaved = sb_bits[_W_PERM_IDX]

    frames_yuv: List[bytes] = []
    for lf in range(V2_SB_FRAMES):
        fidx = sb_idx * V2_SB_FRAMES + lf
        fbits = interleaved[lf * V2_BITS_PER_FRAME : (lf + 1) * V2_BITS_PER_FRAME]
        mask_bits = np.unpackbits(prng_mask(V2_MASK_BYTES_PER_FRAME, fidx + 1), bitorder="big")[:V2_BITS_PER_FRAME]
        wbits = fbits ^ mask_bits
        syms = (wbits[0::3] << 2) | (wbits[1::3] << 1) | wbits[2::3]
        vals = V2_PAM8_U8[V2_GRAY_ENC[syms]].reshape(V2_INNER_ROWS, V2_INNER_COLS)
        y_frame = _W_BORDER.copy()
        y_frame[V2_BLOCK : V2_HEIGHT - V2_BLOCK, V2_BLOCK : V2_WIDTH - V2_BLOCK] = np.repeat(
            np.repeat(vals, V2_BLOCK, axis=0), V2_BLOCK, axis=1
        )
        frames_yuv.append(y_frame.tobytes() + _W_UV)
    return sb_idx, frames_yuv


def pack_model_to_vs2z(
    model_dir: Path,
    out_vs2z: Path,
    model_id: str,
    dtype: str = "q4f16",
    video_name: str = "qwen3_4b_4k.mp4",
) -> Dict:
    """Concatenate all model files in deterministic order and compress into streaming VS2Z."""
    files = sorted(
        [
            p
            for p in model_dir.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(model_dir).parts)
        ],
        key=lambda p: p.relative_to(model_dir).as_posix(),
    )
    file_entries = []
    raw_total = 0
    for f in files:
        rel = f.relative_to(model_dir).as_posix()
        sz = f.stat().st_size
        h = hashlib.sha256()
        with f.open("rb") as fp:
            while True:
                b = fp.read(4 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
        file_entries.append({"p": rel, "o": raw_total, "s": sz, "h": h.hexdigest()})
        raw_total += sz

    num_blocks = math.ceil(raw_total / VS2Z_BLOCK_SIZE)
    out_vs2z.parent.mkdir(parents=True, exist_ok=True)
    print(f"[vs2z] Compressing {len(file_entries)} files ({raw_total/(1024**2):.2f} MB) in {num_blocks} x 256 KB blocks...")

    # Stream raw files into 256 KB chunks and compress in parallel!
    def raw_block_iter():
        buf = bytearray()
        for entry in file_entries:
            fp_path = model_dir / entry["p"]
            with fp_path.open("rb") as fp:
                while True:
                    need = VS2Z_BLOCK_SIZE - len(buf)
                    data = fp.read(need)
                    if not data:
                        break
                    buf.extend(data)
                    if len(buf) == VS2Z_BLOCK_SIZE:
                        yield bytes(buf)
                        buf.clear()
        if buf:
            yield bytes(buf)

    comp_total = 20
    vs2z_sha = hashlib.sha256()
    header = VS2Z_MAGIC + struct.pack("<IIQ", VS2Z_BLOCK_SIZE, num_blocks, raw_total)
    vs2z_sha.update(header)

    workers = max(1, min(os.cpu_count() or 4, 8))
    with out_vs2z.open("wb") as out_f:
        out_f.write(header)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for cblk in tqdm(ex.map(vs2z_compress_block, raw_block_iter(), chunksize=4), total=num_blocks, desc="VS2Z"):
                out_f.write(cblk)
                vs2z_sha.update(cblk)
                comp_total += len(cblk)

    saved_pct = (1.0 - comp_total / raw_total) * 100.0
    print(f"[vs2z] Done: {raw_total/(1024**2):.2f} MB -> {comp_total/(1024**2):.2f} MB (saved {saved_pct:.1f}%)")

    n_sbs = math.ceil(comp_total / V2_SB_CAP_BYTES)
    total_frames = V2_WARMUP_FRAMES + n_sbs * V2_SB_FRAMES
    dur_min = (total_frames / float(V2_FPS)) / 60.0

    return {
        "v": 2,
        "profile": "4k_z",
        "model_id": model_id,
        "dtype": dtype,
        "total_bytes": raw_total,
        "vs2z_bytes": comp_total,
        "vs2z_sha256": vs2z_sha.hexdigest(),
        "codec": {
            "w": V2_WIDTH,
            "h": V2_HEIGHT,
            "b": V2_BLOCK,
            "m": 8,
            "fps": V2_FPS,
            "warmup": V2_WARMUP_FRAMES,
            "sb_frames": V2_SB_FRAMES,
            "ldpc_nb": V2_LDPC_NB,
            "ldpc_kb": V2_LDPC_KB,
            "ldpc_z": V2_LDPC_Z,
            "rs": V2_RS_NSYM,
            "stride": V2_INTERLEAVE_STRIDE,
            "vs2z_block": VS2Z_BLOCK_SIZE,
        },
        "files": file_entries,
        "shards": [
            {
                "id": 0,
                "offset": 0,
                "size": comp_total,
                "sha256": vs2z_sha.hexdigest(),
                "superblocks": n_sbs,
                "frames": total_frames,
                "duration_min": round(dur_min, 2),
                "video": video_name,
                "url": "",
            }
        ],
    }


def encode_vs2z_to_4k_mp4(vs2z_path: Path, out_mp4: Path, workers: int = 4) -> None:
    """Encode a VS2Z file into ONE SINGLE 4K v2-4K Zırhlı MP4 video."""
    vs2z_size = vs2z_path.stat().st_size
    n_sbs = math.ceil(vs2z_size / V2_SB_CAP_BYTES)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = find_ffmpeg()

    proc = subprocess.Popen(
        [
            ff, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{V2_WIDTH}x{V2_HEIGHT}",
            "-r", str(V2_FPS), "-i", "pipe:0",
            "-c:v", "libx264", "-profile:v", "high", "-preset", "veryfast",
            "-crf", "21", "-maxrate", "26000k", "-bufsize", "52000k",
            "-pix_fmt", "yuv420p", "-color_range", "tv", "-g", str(V2_FPS), "-bf", "0",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    # 1) Write 6-second warm-up preamble (36 frames)
    border_y = build_v2_border_y()
    uv_bytes = np.full((V2_WIDTH // 2) * (V2_HEIGHT // 2) * 2, 128, dtype=np.uint8).tobytes()
    wu_rng = np.random.default_rng(999)
    for _ in range(V2_WARMUP_FRAMES):
        vals = V2_PAM8_U8[wu_rng.integers(0, 8, size=(V2_INNER_ROWS, V2_INNER_COLS), dtype=np.uint8)]
        y_frame = border_y.copy()
        y_frame[V2_BLOCK : V2_HEIGHT - V2_BLOCK, V2_BLOCK : V2_WIDTH - V2_BLOCK] = np.repeat(
            np.repeat(vals, V2_BLOCK, axis=0), V2_BLOCK, axis=1
        )
        proc.stdin.write(y_frame.tobytes() + uv_bytes)

    # 2) Stream super-blocks through worker pool in bounded batches so RAM stays low (~1.5 GB)
    def sb_iter():
        with vs2z_path.open("rb") as f:
            for sb_idx in range(n_sbs):
                yield (sb_idx, f.read(V2_SB_CAP_BYTES))

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        # Submit in rolling window of `workers` tasks so we never buffer too many 4K YUV frames in RAM!
        it = sb_iter()
        pending = []
        pbar = tqdm(total=n_sbs, desc="4K v2-Zırhlı SBs")
        for _ in range(workers):
            try:
                pending.append(ex.submit(_encode_superblock_worker, next(it)))
            except StopIteration:
                break

        while pending:
            fut = pending.pop(0)
            _, frames_yuv = fut.result()
            for fy in frames_yuv:
                proc.stdin.write(fy)
            pbar.update(1)
            try:
                pending.append(ex.submit(_encode_superblock_worker, next(it)))
            except StopIteration:
                pass
        pbar.close()

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(proc.stderr.read().decode("utf-8", errors="ignore"))
    print(f"[ok] Wrote 4K MP4: {out_mp4} ({out_mp4.stat().st_size/(1024**3):.2f} GB)")


def decode_4k_mp4_to_vs2z(mp4_path: Path, expected_vs2z_bytes: int) -> Tuple[bytes, int, int]:
    """Decode a v2-4K Zırhlı MP4 back to exact VS2Z bytes; returns (data, ldpc_unconv, rs_rep)."""
    n_sbs = math.ceil(expected_vs2z_bytes / V2_SB_CAP_BYTES)
    qc = V2QCLDPC()
    rs_dec = RSCodec(V2_RS_NSYM, nsize=RS_NSIZE, fcr=RS_FCR, prim=RS_PRIM, generator=RS_GENERATOR)

    border_exp = build_v2_border_y().astype(np.float32)
    bmask = np.zeros((V2_HEIGHT, V2_WIDTH), dtype=bool)
    for r in range(V2_HEIGHT // V2_BLOCK):
        for c in range(V2_WIDTH // V2_BLOCK):
            if r == 0 or r == (V2_HEIGHT // V2_BLOCK) - 1 or c == 0 or c == (V2_WIDTH // V2_BLOCK) - 1:
                bmask[r * V2_BLOCK : (r + 1) * V2_BLOCK, c * V2_BLOCK : (c + 1) * V2_BLOCK] = True

    # Forward gather index: deint[i] = sb_llr[(i * STRIDE) % SB_RAW_BITS]
    i_idx = np.arange(V2_N_LDPC_PER_SB * V2_LDPC_N, dtype=np.int64)
    deint_idx = ((i_idx * V2_INTERLEAVE_STRIDE) % V2_SB_RAW_BITS).astype(np.int32)

    ff = find_ffmpeg()
    dec = subprocess.Popen(
        [ff, "-loglevel", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert dec.stdout is not None

    y_sz = V2_WIDTH * V2_HEIGHT
    f_sz = y_sz + y_sz // 2
    for _ in range(V2_WARMUP_FRAMES):
        dec.stdout.read(f_sz)

    out_chunks: List[bytes] = []
    tot_unconv = 0
    tot_rs = 0
    for sb_idx in range(n_sbs):
        sb_llr = np.empty(V2_SB_RAW_BITS, dtype=np.float32)
        for lf in range(V2_SB_FRAMES):
            fidx = sb_idx * V2_SB_FRAMES + lf
            raw = dec.stdout.read(f_sz)
            if len(raw) < f_sz:
                raise RuntimeError(f"Premature EOF at SB {sb_idx} frame {lf}")
            y = np.frombuffer(raw[:y_sz], dtype=np.uint8).reshape(V2_HEIGHT, V2_WIDTH).astype(np.float32)
            sig = max(2.5, float(np.std(y[bmask] - border_exp[bmask])) * 0.75)
            means = y[V2_BLOCK : V2_HEIGHT - V2_BLOCK, V2_BLOCK : V2_WIDTH - V2_BLOCK].reshape(
                V2_INNER_ROWS, V2_BLOCK, V2_INNER_COLS, V2_BLOCK
            ).mean(axis=(1, 3)).reshape(-1)
            inv_2var = np.float32(1.0 / (2.0 * sig * sig))
            llr_f = np.empty(V2_BITS_PER_FRAME, dtype=np.float32)
            for b in range(3):
                d0 = np.min((means[:, None] - V2_S0_LEVELS[b][None, :]) ** 2, axis=1)
                d1 = np.min((means[:, None] - V2_S1_LEVELS[b][None, :]) ** 2, axis=1)
                llr_f[b::3] = np.clip((d1 - d0) * inv_2var, -25.0, 25.0)
            mask_bits = np.unpackbits(prng_mask(V2_MASK_BYTES_PER_FRAME, fidx + 1), bitorder="big")[:V2_BITS_PER_FRAME]
            llr_f = np.where(mask_bits == 1, -llr_f, llr_f)
            sb_llr[lf * V2_BITS_PER_FRAME : (lf + 1) * V2_BITS_PER_FRAME] = llr_f

        deint = sb_llr[deint_idx].reshape(V2_N_LDPC_PER_SB, V2_LDPC_N)
        dec_u, conv = qc.decode_batch(deint, max_iter=35, alpha=0.75, bs=64)
        tot_unconv += int(np.sum(~conv))

        info_bytes = np.packbits(dec_u.reshape(-1), bitorder="big")
        byte_erased = np.repeat(~conv, V2_LDPC_K_BYTES)
        codewords = info_bytes[: V2_N_RS_PER_SB * RS_NSIZE].reshape((RS_NSIZE, V2_N_RS_PER_SB)).T
        cw_erased = byte_erased[: V2_N_RS_PER_SB * RS_NSIZE].reshape((RS_NSIZE, V2_N_RS_PER_SB)).T

        sb_out = []
        for i in range(V2_N_RS_PER_SB):
            epos = np.flatnonzero(cw_erased[i]).tolist()
            if epos and len(epos) <= V2_RS_NSYM:
                msg, _, errpos = rs_dec.decode(bytes(codewords[i]), erase_pos=epos)
            else:
                msg, _, errpos = rs_dec.decode(bytes(codewords[i]))
            tot_rs += len(errpos)
            sb_out.append(bytes(msg))
        out_chunks.append(b"".join(sb_out))

    dec.stdout.close()
    dec.wait()
    return b"".join(out_chunks)[:expected_vs2z_bytes], tot_unconv, tot_rs


def run_self_test() -> None:
    """End-to-end bit-exact SHA-256 test: Raw 2.5 MB -> VS2Z -> 4K MP4 -> X 4K Transcode -> Decode -> Raw!"""
    work = Path("encoder/test_output/v2_4k_selftest")
    work.mkdir(parents=True, exist_ok=True)

    # Use real weights from Qwen3-4B if downloaded, else Qwen3-1.7B
    p4b = Path("encoder/models/onnx-community__Qwen3-4B-Instruct-2507-ONNX/onnx/model_q4f16.onnx_data")
    p17 = Path("encoder/models/onnx-community__Qwen3-1.7B-ONNX/onnx/model_q4f16.onnx")
    src = p4b if p4b.exists() else p17
    with src.open("rb") as f:
        f.seek(200 * 1024 * 1024)
        raw_data = f.read(2560 * 1024)  # 2.5 MB real weights
    orig_sha = hashlib.sha256(raw_data).hexdigest()

    # 1) VS2Z compress
    n_blks = math.ceil(len(raw_data) / VS2Z_BLOCK_SIZE)
    vs2z_parts = [VS2Z_MAGIC + struct.pack("<IIQ", VS2Z_BLOCK_SIZE, n_blks, len(raw_data))]
    for i in range(n_blks):
        vs2z_parts.append(vs2z_compress_block(raw_data[i * VS2Z_BLOCK_SIZE : (i + 1) * VS2Z_BLOCK_SIZE]))
    vs2z_bytes = b"".join(vs2z_parts)
    vs2z_path = work / "test.vs2z"
    vs2z_path.write_bytes(vs2z_bytes)
    print(f"[1/4] VS2Z: {len(raw_data)/1024:.1f} KB -> {len(vs2z_bytes)/1024:.1f} KB ({len(vs2z_bytes)/len(raw_data):.3f}x)")

    # 2) Encode to 4K MP4
    raw_mp4 = work / "test_raw.mp4"
    encode_vs2z_to_4k_mp4(vs2z_path, raw_mp4, workers=2)

    # 3) Simulate X 4K transcode (-crf 27 -maxrate 20000k -bufsize 20000k)
    x_mp4 = work / "test_x4k.mp4"
    ff = find_ffmpeg()
    subprocess.run(
        [
            ff, "-y", "-loglevel", "error", "-i", str(raw_mp4),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "27", "-maxrate", "20000k", "-bufsize", "20000k",
            str(x_mp4),
        ],
        check=True,
    )
    print(f"[3/4] X 4K Transcoded MP4: {x_mp4.stat().st_size/(1024*1024):.2f} MB")

    # 4) Decode & VS2Z decompress & verify SHA-256
    t0 = time.perf_counter()
    rec_vs2z, unconv, rs_rep = decode_4k_mp4_to_vs2z(x_mp4, len(vs2z_bytes))
    rec_raw = vs2z_decompress_stream(rec_vs2z)
    dt = time.perf_counter() - t0
    rec_sha = hashlib.sha256(rec_raw).hexdigest()
    assert rec_sha == orig_sha, f"SHA mismatch: {rec_sha} != {orig_sha}"
    print(f"[4/4] PASS (100% BIT-EXACT SHA-256 = {rec_sha[:16]}...) | LDPC_unconv={unconv}, RS={rs_rep}B | dec={dt:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--encode-full", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=Path("encoder/models/onnx-community__Qwen3-4B-Instruct-2507-ONNX"))
    ap.add_argument("--model-id", type=str, default="onnx-community/Qwen3-4B-Instruct-2507-ONNX")
    ap.add_argument("--out-dir", type=Path, default=Path("encoder/output/qwen3_4b_v2"))
    ap.add_argument("--video-name", type=str, default="qwen3_4b_4k.mp4")
    ap.add_argument("--dtype", type=str, default="q4f16")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.encode_full:
        out_vs2z = args.out_dir / "payload.vs2z"
        manifest = pack_model_to_vs2z(args.model_dir, out_vs2z, args.model_id, dtype=args.dtype, video_name=args.video_name)
        (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        encode_vs2z_to_4k_mp4(out_vs2z, args.out_dir / args.video_name, workers=args.workers)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
