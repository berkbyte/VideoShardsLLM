"""
Mandatory X (Twitter) aggressive H.264 re-compression roundtrip test.

Takes a real shard (or creates a small slice from a downloaded model shard),
encodes it to MP4, runs it through X's aggressive re-encoding profile:
    libx264 -pix_fmt yuv420p -crf 27 -maxrate 4500k -bufsize 9000k
then decodes with the Python reference decoder, repairs with Reed-Solomon,
and verifies a 100% bit-exact SHA-256 match.

If any bit error remains, automatically escalates block_size / RS redundancy
until 100% bit-exact recovery passes.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

from decode_shard import decode_mp4_to_shard
from encode_shards import encode_single_shard
from protocol import find_ffmpeg


def simulate_x_transcode(input_mp4: Path, output_mp4: Path) -> None:
    ffmpeg_bin = find_ffmpeg()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(input_mp4),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "27",
        "-maxrate",
        "4500k",
        "-bufsize",
        "9000k",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"X simulation FFmpeg failed: {res.stderr}")


def run_roundtrip(
    shard_path: Path,
    work_dir: Path,
    configs: List[Tuple[int, int, int]],
) -> Tuple[int, int, int]:
    """
    Try (block_size, rs_nsym, repeat_frames) configs in order until 100% bit-exact
    SHA-256 match is achieved after aggressive X H.264 re-compression.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    orig_bytes = shard_path.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    print(f"[test] Source shard: {shard_path} ({len(orig_bytes)} bytes, sha256={orig_sha})")

    for block_size, rs_nsym, repeat_frames in configs:
        print(
            f"\n[try] block_size={block_size}x{block_size}, rs_nsym={rs_nsym} "
            f"({rs_nsym / (255 - rs_nsym) * 100:.1f}% FEC), repeat={repeat_frames}"
        )
        raw_mp4 = work_dir / f"test_b{block_size}_rs{rs_nsym}_raw.mp4"
        x_mp4 = work_dir / f"test_b{block_size}_rs{rs_nsym}_x_reencoded.mp4"

        enc_info = encode_single_shard(
            shard_path=shard_path,
            output_mp4=raw_mp4,
            shard_id=0,
            block_size=block_size,
            rs_nsym=rs_nsym,
            fps=30,
            repeat_frames=repeat_frames,
            show_progress=False,
        )
        print(
            f"  [encoded] {raw_mp4.name} ({enc_info['video_bytes'] / 1024:.1f} KB, "
            f"{enc_info['data_frames']} data frames, {enc_info['duration_sec']}s)"
        )

        simulate_x_transcode(raw_mp4, x_mp4)
        print(f"  [x-sim]   {x_mp4.name} ({x_mp4.stat().st_size / 1024:.1f} KB after crf=27 4500k)")

        try:
            dec = decode_mp4_to_shard(x_mp4, block_size=block_size, rs_nsym=rs_nsym)
        except Exception as exc:
            print(f"  [FAIL] Decode error: {exc}")
            continue

        print(
            f"  [decoded] frames={dec.unique_frames_decoded}/{dec.expected_frames}, "
            f"failed_frames={dec.failed_frames}, rs_corrected={dec.rs_corrected_bytes} bytes"
        )
        print(f"  [sha256]  orig={orig_sha}")
        print(f"  [sha256]  dec ={dec.sha256}")

        if dec.sha256 == orig_sha and dec.data == orig_bytes:
            print(
                f"\n[PASS] 100% BIT-EXACT SHA-256 MATCH after aggressive X H.264 re-encode! "
                f"(block_size={block_size}, rs_nsym={rs_nsym}, repeat={repeat_frames})"
            )
            return block_size, rs_nsym, repeat_frames
        else:
            print("  [FAIL] SHA-256 mismatch! Escalating parameters...")

    raise RuntimeError("All configurations failed the X H.264 roundtrip test!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run X H.264 re-compression roundtrip test.")
    parser.add_argument(
        "--shard",
        type=Path,
        default=None,
        help="Path to an existing shard file. If omitted, uses first 512 KB of dev shard_000.bin.",
    )
    parser.add_argument(
        "--slice-kb",
        type=int,
        default=512,
        help="When slicing a real model shard for fast roundtrip testing, how many KB to test.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "test_output",
    )
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.shard is not None:
        test_shard = args.shard
    else:
        dev_shard = Path(__file__).resolve().parent / "shards" / "dev" / "shard_000.bin"
        if not dev_shard.exists():
            raise FileNotFoundError(
                f"{dev_shard} not found. Run download_and_shard.py --profile dev first."
            )
        test_shard = args.work_dir / f"real_model_slice_{args.slice_kb}kb.bin"
        with dev_shard.open("rb") as f:
            test_shard.write_bytes(f.read(args.slice_kb * 1024))

    # Escalation ladder: start with default 8x8 + 25% RS, escalate if needed
    configs = [
        (8, 51, 1),   # Default: 8x8 blocks, 25% RS (51/204)
        (8, 75, 1),   # 8x8 blocks, ~41.7% RS
        (12, 51, 1),  # 12x12 blocks, 25% RS
        (12, 75, 2),  # 12x12 blocks, ~41.7% RS, 2x frame repeat
    ]

    try:
        run_roundtrip(test_shard, args.work_dir, configs)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
