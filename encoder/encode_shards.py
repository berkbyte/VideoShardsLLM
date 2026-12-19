"""
Encode binary shards into H.264 YUV 4:2:0 Luma-only 1920x1080 MP4 videos
and generate a compact manifest.json suitable for X posts/Articles.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

from protocol import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RS_NSYM,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    FrameCodec,
    find_ffmpeg,
)


def encode_single_shard(
    shard_path: Path,
    output_mp4: Path,
    shard_id: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
    rs_nsym: int = DEFAULT_RS_NSYM,
    fps: int = 30,
    repeat_frames: int = 1,
    crf: int = 18,
    preset: str = "fast",
    show_progress: bool = True,
) -> Dict:
    """Encode a single binary shard file to a 1920x1080 yuv420p H.264 MP4."""
    codec = FrameCodec(block_size=block_size, rs_nsym=rs_nsym)
    cap = codec.geo.payload_capacity

    data = shard_path.read_bytes()
    total_bytes = len(data)
    total_frames = max(1, math.ceil(total_bytes / cap))

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = find_ffmpeg()

    # Neutral chroma planes (U=128, V=128) for YUV 4:2:0
    chroma_size = (FRAME_WIDTH // 2) * (FRAME_HEIGHT // 2)
    uv_bytes = np.full(chroma_size * 2, 128, dtype=np.uint8).tobytes()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-g",
        str(fps),
        "-bf",
        "0",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    iterator = range(total_frames)
    if show_progress:
        iterator = tqdm(
            iterator,
            desc=f"Encoding shard {shard_id:03d} ({shard_path.name})",
            unit="frame",
        )

    try:
        for frame_idx in iterator:
            start = frame_idx * cap
            chunk = data[start : start + cap]
            y_plane = codec.encode_frame_y_plane(
                shard_id=shard_id,
                frame_index=frame_idx,
                total_frames=total_frames,
                payload=chunk,
            )
            frame_raw = y_plane.tobytes() + uv_bytes
            for _ in range(repeat_frames):
                proc.stdin.write(frame_raw)
    finally:
        proc.stdin.close()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encode failed (code {ret}): {stderr_data}")

    return {
        "shard_id": shard_id,
        "video_file": output_mp4.name,
        "video_bytes": output_mp4.stat().st_size,
        "raw_bytes": total_bytes,
        "data_frames": total_frames,
        "video_frames": total_frames * repeat_frames,
        "duration_sec": round((total_frames * repeat_frames) / fps, 2),
    }


def build_manifest(
    plan: Dict,
    encoded_shards: List[Dict],
    block_size: int,
    rs_nsym: int,
    fps: int,
    repeat_frames: int,
    base_url: Optional[str] = None,
) -> Dict:
    """Build compact manifest.json suitable for embedding in an X post or Article."""
    manifest_shards = []
    for s_plan, s_enc in zip(plan["shards"], encoded_shards):
        video_name = s_enc["video_file"]
        url = (
            f"{base_url.rstrip('/')}/{video_name}"
            if base_url
            else f"REPLACE_WITH_X_VIDEO_OR_TWEET_URL/{video_name}"
        )
        manifest_shards.append(
            {
                "id": s_plan["id"],
                "offset": s_plan["offset"],
                "size": s_plan["size"],
                "sha256": s_plan["sha256"],
                "frames": s_enc["data_frames"],
                "video": video_name,
                "url": url,
            }
        )

    return {
        "v": 1,
        "profile": plan["profile"],
        "model_id": plan["model_id"],
        "dtype": plan["dtype"],
        "total_bytes": plan["total_bytes"],
        "codec": {
            "w": FRAME_WIDTH,
            "h": FRAME_HEIGHT,
            "b": block_size,
            "rs": rs_nsym,
            "fps": fps,
            "rep": repeat_frames,
        },
        "files": [
            {
                "p": f["path"],
                "o": f["offset"],
                "s": f["size"],
                "h": f["sha256"],
            }
            for f in plan["files"]
        ],
        "shards": manifest_shards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode model shards to H.264 MP4 videos.")
    parser.add_argument("--profile", choices=["dev", "prod"], default="dev")
    parser.add_argument("--shards-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--block-size", type=int, choices=[8, 12], default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--rs-nsym", type=int, default=DEFAULT_RS_NSYM)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--repeat-frames", type=int, default=1)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", type=str, default="fast")
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument(
        "--max-shards",
        type=int,
        default=None,
        help="Optional limit on number of shards to encode (for quick testing)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(4, (os.cpu_count() or 2))),
        help="Parallel shard encoding workers (default: min(4, cpu_count))",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    shards_dir = args.shards_dir or (root / "shards" / args.profile)
    output_dir = args.output_dir or (root / "output" / args.profile)
    output_dir.mkdir(parents=True, exist_ok=True)

    plan_path = shards_dir / "shard_plan.json"
    if not plan_path.exists():
        raise FileNotFoundError(
            f"{plan_path} not found. Run download_and_shard.py --profile {args.profile} first."
        )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    shards_to_encode = plan["shards"]
    if args.max_shards is not None:
        shards_to_encode = shards_to_encode[: args.max_shards]

    encoded_by_id: Dict[int, Dict] = {}
    num_workers = max(1, min(args.workers, len(shards_to_encode)))

    if num_workers == 1:
        for s in shards_to_encode:
            shard_path = shards_dir / s["filename"]
            out_mp4 = output_dir / f"shard_{s['id']:03d}.mp4"
            info = encode_single_shard(
                shard_path=shard_path,
                output_mp4=out_mp4,
                shard_id=s["id"],
                block_size=args.block_size,
                rs_nsym=args.rs_nsym,
                fps=args.fps,
                repeat_frames=args.repeat_frames,
                crf=args.crf,
                preset=args.preset,
                show_progress=True,
            )
            encoded_by_id[s["id"]] = info
            print(
                f"  [mp4] {out_mp4.name}: {info['video_bytes'] / (1024*1024):.2f} MB, "
                f"{info['data_frames']} data frames, {info['duration_sec']}s",
                flush=True,
            )
    else:
        print(f"[encode] Encoding {len(shards_to_encode)} shards using {num_workers} parallel workers...")
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            futures = {}
            for s in shards_to_encode:
                shard_path = shards_dir / s["filename"]
                out_mp4 = output_dir / f"shard_{s['id']:03d}.mp4"
                fut = pool.submit(
                    encode_single_shard,
                    shard_path,
                    out_mp4,
                    s["id"],
                    args.block_size,
                    args.rs_nsym,
                    args.fps,
                    args.repeat_frames,
                    args.crf,
                    args.preset,
                    False,
                )
                futures[fut] = (s["id"], out_mp4)

            for fut in as_completed(futures):
                sid, out_mp4 = futures[fut]
                info = fut.result()
                encoded_by_id[sid] = info
                print(
                    f"  [mp4] {out_mp4.name}: {info['video_bytes'] / (1024*1024):.2f} MB, "
                    f"{info['data_frames']} data frames, {info['duration_sec']}s "
                    f"({len(encoded_by_id)}/{len(shards_to_encode)})",
                    flush=True,
                )

    encoded_shards = [encoded_by_id[s["id"]] for s in shards_to_encode]

    # Also write compact manifest.json
    sub_plan = dict(plan)
    sub_plan["shards"] = shards_to_encode
    manifest = build_manifest(
        plan=sub_plan,
        encoded_shards=encoded_shards,
        block_size=args.block_size,
        rs_nsym=args.rs_nsym,
        fps=args.fps,
        repeat_frames=args.repeat_frames,
        base_url=args.base_url,
    )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    manifest_pretty = output_dir / "manifest.pretty.json"
    manifest_pretty.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ok] Manifest written: {manifest_path} ({manifest_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
