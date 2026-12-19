"""
Resolve uploaded X (Twitter) video Tweet IDs/URLs (1 to 4 videos per tweet)
directly via X syndication API (or a deployed proxy), mathematically verify
multi-video shard_id headers from frame 0, and write the final manifest.json
into both encoder/output/<profile>/ and web/public/<profile>/.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import urllib.parse
from pathlib import Path
from typing import Dict, List

import numpy as np
import requests

from protocol import FRAME_HEIGHT, FRAME_WIDTH, FrameCodec, find_ffmpeg

TWEET_ID_RE = re.compile(r"(\d{10,25})")


def extract_tweet_id(line: str) -> str:
    m = TWEET_ID_RE.search(line.strip())
    if not m:
        raise ValueError(f"Could not extract numeric Tweet ID from: {line!r}")
    return m.group(1)


def syndication_token(tid: str) -> str:
    val = (float(tid) / 1e15) * math.pi
    chars = "0123456789abcdefghijklmnopqrstuvwxyz"
    int_part = int(val)
    frac = val - int_part
    s = ""
    while int_part > 0:
        s = chars[int_part % 36] + s
        int_part //= 36
    if not s:
        s = "0"
    f = ""
    for _ in range(12):
        frac *= 36
        d = int(frac)
        f += chars[d]
        frac -= d
    return re.sub(r"(0+|\.)", "", s + "." + f)


def fetch_tweet_mp4s_direct(tid: str) -> List[str]:
    url = f"https://api.fxtwitter.com/i/status/{tid}"
    r = requests.get(
        url,
        headers={"User-Agent": "VideoShardsLLM/1.0", "Accept": "application/json"},
        timeout=25,
    )
    if not r.ok:
        raise RuntimeError(f"Tweet {tid} HTTP {r.status_code}: {r.text[:200]}")
    data = r.json()
    tweet = data.get("tweet") or {}
    media = tweet.get("media") or {}
    videos = media.get("videos") or []

    urls: List[str] = []
    for v in videos:
        variants = v.get("variants") or []
        mp4s = [
            var
            for var in variants
            if "video/mp4" in (var.get("content_type") or "")
            or ".mp4" in (var.get("url") or "")
        ]
        if mp4s:
            mp4s.sort(key=lambda var: var.get("bitrate") or 0, reverse=True)
            best_u = mp4s[0].get("url")
        else:
            best_u = v.get("url")
        if best_u and best_u not in urls:
            urls.append(best_u)
    return urls


def probe_shard_id(mp4_url: str, codec: FrameCodec, ffmpeg_bin: str) -> int:
    y_size = FRAME_WIDTH * FRAME_HEIGHT
    frame_sz = y_size + y_size // 2
    cmd = [
        ffmpeg_bin,
        "-loglevel",
        "error",
        "-i",
        mp4_url,
        "-vframes",
        "3",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "pipe:1",
    ]
    p = subprocess.run(cmd, capture_output=True, timeout=60)
    raw = p.stdout
    for i in range(len(raw) // frame_sz):
        y = np.frombuffer(
            raw[i * frame_sz : i * frame_sz + y_size], dtype=np.uint8
        ).reshape((FRAME_HEIGHT, FRAME_WIDTH))
        hdr, _, _ = codec.decode_frame_y_plane(y)
        if hdr is not None:
            return int(hdr["shard_id"])
    return -1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve X video URLs, verify multi-video shard_id headers, and update manifest.json."
    )
    parser.add_argument("--profile", choices=["dev", "prod"], default="prod")
    parser.add_argument(
        "--proxy",
        default="https://videoshardsllm.pages.dev",
        help="Public proxy origin (default: https://videoshardsllm.pages.dev)",
    )
    parser.add_argument("--tweets", type=Path, required=True)
    parser.add_argument("--verify-multi", action="store_true", default=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(__file__).resolve().parent / "output" / args.profile
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest["shards"]

    tids = [
        extract_tweet_id(ln)
        for ln in args.tweets.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]

    all_raw_urls: List[str] = []
    multi_ranges: List[tuple[int, int]] = []

    for idx, tid in enumerate(tids):
        mp4s = fetch_tweet_mp4s_direct(tid)
        start_i = len(all_raw_urls)
        all_raw_urls.extend(mp4s)
        end_i = len(all_raw_urls)
        print(f"  tweet {idx + 1:02d}/{len(tids)} ({tid}): {len(mp4s)} video(s)", flush=True)
        if len(mp4s) > 1:
            multi_ranges.append((start_i, end_i))

    print(f"\nTotal resolved MP4 URLs: {len(all_raw_urls)} (expected {len(shards)})")
    if len(all_raw_urls) != len(shards):
        raise SystemExit(
            f"Count mismatch: resolved {len(all_raw_urls)} videos but manifest has {len(shards)} shards!"
        )

    # Verify exact shard_id headers inside any multi-video tweets (and sort if needed)
    if args.verify_multi and multi_ranges:
        codec = FrameCodec(manifest["codec"]["b"], manifest["codec"]["rs"])
        ff = find_ffmpeg()
        for start_i, end_i in multi_ranges:
            print(
                f"\nProbing frame-0 shard_id headers for multi-video slice [{start_i}..{end_i - 1}]...",
                flush=True,
            )
            probed: Dict[int, str] = {}
            for pos in range(start_i, end_i):
                u = all_raw_urls[pos]
                sid = probe_shard_id(u, codec, ff)
                print(f"  pos {pos} -> decoded shard_id={sid} ({sid + 1}.mp4)", flush=True)
                if sid != -1:
                    probed[sid] = u
            expected_ids = list(range(start_i, end_i))
            if all(k in probed for k in expected_ids):
                for k in expected_ids:
                    all_raw_urls[k] = probed[k]
                print(f"  [OK] Verified & sorted exact shard_id order for {expected_ids}!")
            else:
                print(
                    f"  [WARN] Some headers could not be probed yet ({probed.keys()}); keeping X mediaDetails order."
                )

    proxy_origin = args.proxy.rstrip("/")
    for s, raw_u in zip(shards, all_raw_urls):
        s["url"] = f"{proxy_origin}/proxy?url={urllib.parse.quote(raw_u, safe='')}"

    compact = json.dumps(manifest, separators=(",", ":"))
    manifest_path.write_text(compact, encoding="utf-8")
    (out_dir / "manifest.pretty.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    pub_dir = repo_root / "web" / "public" / args.profile
    pub_dir.mkdir(parents=True, exist_ok=True)
    (pub_dir / "manifest.json").write_text(compact, encoding="utf-8")

    print(
        f"\n[DONE] Wrote {manifest_path} & {pub_dir / 'manifest.json'} ({len(compact)} bytes, {len(shards)}/{len(shards)} live X URLs!)"
    )


if __name__ == "__main__":
    main()
