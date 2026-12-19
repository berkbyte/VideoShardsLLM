"""
Python reference decoder: reads an MP4 via FFmpeg raw YUV420p pipe, extracts
the Luma (Y) plane, performs Reed-Solomon error correction, orders frames by
frame_index (handling duplicated or skipped frames), and verifies SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from protocol import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RS_NSYM,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    FrameCodec,
    find_ffmpeg,
)


@dataclass
class DecodeResult:
    data: bytes
    sha256: str
    frames_read: int
    unique_frames_decoded: int
    expected_frames: int
    duplicate_frames: int
    failed_frames: int
    rs_corrected_bytes: int


def decode_mp4_to_shard(
    mp4_path: Path,
    block_size: int = DEFAULT_BLOCK_SIZE,
    rs_nsym: int = DEFAULT_RS_NSYM,
) -> DecodeResult:
    codec = FrameCodec(block_size=block_size, rs_nsym=rs_nsym)
    ffmpeg_bin = find_ffmpeg()

    cmd = [
        ffmpeg_bin,
        "-loglevel",
        "error",
        "-i",
        str(mp4_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    y_size = FRAME_WIDTH * FRAME_HEIGHT
    uv_size = y_size // 2
    frame_size = y_size + uv_size

    frames: Dict[int, bytes] = {}
    expected_frames = 0
    frames_read = 0
    duplicate_frames = 0
    failed_frames = 0
    rs_corrected_bytes = 0

    try:
        while True:
            raw = proc.stdout.read(frame_size)
            if not raw or len(raw) < frame_size:
                break
            frames_read += 1
            y_plane = np.frombuffer(raw[:y_size], dtype=np.uint8).reshape(
                (FRAME_HEIGHT, FRAME_WIDTH)
            )
            header, payload, corrected = codec.decode_frame_y_plane(y_plane)
            rs_corrected_bytes += corrected
            if header is None or payload is None:
                failed_frames += 1
                continue

            expected_frames = header["total_frames"]
            idx = header["frame_index"]
            if idx in frames:
                duplicate_frames += 1
            else:
                frames[idx] = payload
    finally:
        proc.stdout.close()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg decode failed (code {ret}): {stderr_data}")

    if expected_frames == 0:
        raise RuntimeError("No valid XLLM frames could be decoded from MP4.")

    missing = [i for i in range(expected_frames) if i not in frames]
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)}/{expected_frames} frames (first few: {missing[:10]})"
        )

    assembled = b"".join(frames[i] for i in range(expected_frames))
    digest = hashlib.sha256(assembled).hexdigest()

    return DecodeResult(
        data=assembled,
        sha256=digest,
        frames_read=frames_read,
        unique_frames_decoded=len(frames),
        expected_frames=expected_frames,
        duplicate_frames=duplicate_frames,
        failed_frames=failed_frames,
        rs_corrected_bytes=rs_corrected_bytes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode an encoded shard MP4 back to raw bytes.")
    parser.add_argument("mp4", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--block-size", type=int, choices=[8, 12], default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--rs-nsym", type=int, default=DEFAULT_RS_NSYM)
    parser.add_argument("--expected-sha256", type=str, default=None)
    args = parser.parse_args()

    res = decode_mp4_to_shard(args.mp4, block_size=args.block_size, rs_nsym=args.rs_nsym)
    print(
        f"[decoded] {len(res.data)} bytes | frames={res.unique_frames_decoded}/{res.expected_frames} "
        f"(read={res.frames_read}, dup={res.duplicate_frames}, failed={res.failed_frames}) | "
        f"RS corrected={res.rs_corrected_bytes} bytes | sha256={res.sha256}"
    )
    if args.output:
        args.output.write_bytes(res.data)
    if args.expected_sha256 and res.sha256 != args.expected_sha256:
        raise SystemExit(
            f"SHA-256 MISMATCH! expected={args.expected_sha256} actual={res.sha256}"
        )


if __name__ == "__main__":
    main()
