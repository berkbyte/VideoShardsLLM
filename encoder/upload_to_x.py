"""
Resumable, checkpoint-safe X (Twitter) chunked video uploader for VideoShardsLLM.

Reads OAuth 1.0a credentials from ../.env:
  X_API_KEY=...
  X_API_SECRET=...
  X_ACCESS_TOKEN=...
  X_ACCESS_SECRET=...

Uploads all MP4 shards in encoder/output/<profile>/ as a single clean X thread
using X's official chunked media/upload (INIT/APPEND/FINALIZE/STATUS) + v2 /2/tweets API.
Saves progress after every single shard so it can resume cleanly if interrupted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import requests
from requests_oauthlib import OAuth1

UPLOAD_URL = "https://upload.twitter.com/1.1/media/upload.json"
TWEET_V2_URL = "https://api.twitter.com/2/tweets"
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB per APPEND chunk


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def build_auth() -> OAuth1:
    keys = ["X_API_KEY", "X_API_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_SECRET"]
    missing = [k for k in keys if not os.environ.get(k)]
    if missing:
        raise SystemExit(
            f"Missing required X API credentials in .env: {', '.join(missing)}"
        )
    return OAuth1(
        os.environ["X_API_KEY"],
        os.environ["X_API_SECRET"],
        os.environ["X_ACCESS_TOKEN"],
        os.environ["X_ACCESS_SECRET"],
    )


def upload_video_chunked(auth: OAuth1, mp4_path: Path) -> str:
    total_bytes = mp4_path.stat().st_size
    print(f"  [INIT] {mp4_path.name} ({total_bytes / (1024*1024):.2f} MB)...", flush=True)

    # 1. INIT
    init_resp = requests.post(
        UPLOAD_URL,
        auth=auth,
        data={
            "command": "INIT",
            "total_bytes": str(total_bytes),
            "media_type": "video/mp4",
            "media_category": "tweet_video",
        },
        timeout=60,
    )
    if not init_resp.ok:
        raise RuntimeError(f"INIT failed ({init_resp.status_code}): {init_resp.text}")
    media_id = init_resp.json()["media_id_string"]

    # 2. APPEND chunks
    seg_idx = 0
    bytes_sent = 0
    with mp4_path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            for attempt in range(4):
                app_resp = requests.post(
                    UPLOAD_URL,
                    auth=auth,
                    data={
                        "command": "APPEND",
                        "media_id": media_id,
                        "segment_index": str(seg_idx),
                    },
                    files={"media": chunk},
                    timeout=120,
                )
                if app_resp.ok:
                    break
                if attempt == 3:
                    raise RuntimeError(
                        f"APPEND seg={seg_idx} failed ({app_resp.status_code}): {app_resp.text}"
                    )
                time.sleep(3 * (attempt + 1))

            bytes_sent += len(chunk)
            seg_idx += 1
            if seg_idx % 10 == 0 or bytes_sent == total_bytes:
                pct = bytes_sent / total_bytes * 100
                print(
                    f"  [APPEND] {mp4_path.name}: {pct:5.1f}% ({bytes_sent / (1024*1024):.1f} MB)",
                    flush=True,
                )

    # 3. FINALIZE
    fin_resp = requests.post(
        UPLOAD_URL,
        auth=auth,
        data={"command": "FINALIZE", "media_id": media_id},
        timeout=60,
    )
    if not fin_resp.ok:
        raise RuntimeError(f"FINALIZE failed ({fin_resp.status_code}): {fin_resp.text}")
    fin_json = fin_resp.json()

    # 4. Poll STATUS until processing succeeds
    proc = fin_json.get("processing_info")
    while proc:
        state = proc.get("state")
        if state == "succeeded":
            print(f"  [STATUS] {mp4_path.name} processing succeeded!", flush=True)
            break
        if state == "failed":
            raise RuntimeError(f"X video processing failed: {proc}")
        wait_s = int(proc.get("check_after_secs", 5))
        pct = proc.get("progress_percent", 0)
        print(
            f"  [STATUS] {mp4_path.name} {state} ({pct}%) — checking in {wait_s}s...",
            flush=True,
        )
        time.sleep(max(2, wait_s))
        st_resp = requests.get(
            UPLOAD_URL,
            auth=auth,
            params={"command": "STATUS", "media_id": media_id},
            timeout=60,
        )
        if not st_resp.ok:
            raise RuntimeError(f"STATUS failed ({st_resp.status_code}): {st_resp.text}")
        proc = st_resp.json().get("processing_info")

    return media_id


def post_tweet(
    auth: OAuth1,
    text: str,
    media_id: Optional[str] = None,
    reply_to_id: Optional[str] = None,
) -> str:
    payload: Dict = {"text": text}
    if media_id:
        payload["media"] = {"media_ids": [media_id]}
    if reply_to_id:
        payload["reply"] = {"in_reply_to_tweet_id": reply_to_id}

    resp = requests.post(TWEET_V2_URL, auth=auth, json=payload, timeout=60)
    if not resp.ok:
        raise RuntimeError(f"POST /2/tweets failed ({resp.status_code}): {resp.text}")
    return resp.json()["data"]["id"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload all encoded MP4 shards to X as a single thread."
    )
    parser.add_argument("--profile", choices=["dev", "prod"], default="prod")
    parser.add_argument("--delay-sec", type=int, default=4)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify X API credentials without posting anything.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    load_dotenv(repo_root / ".env")
    auth = build_auth()

    if args.verify_only:
        r = requests.get(
            "https://api.twitter.com/2/users/me", auth=auth, timeout=30
        )
        if not r.ok:
            raise SystemExit(f"Auth verify failed ({r.status_code}): {r.text}")
        user = r.json().get("data", {})
        print(f"[OK] Authenticated as @{user.get('username')} (id={user.get('id')})")
        return

    out_dir = Path(__file__).resolve().parent / "output" / args.profile
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest["shards"]
    total = len(shards)

    state_path = out_dir / "upload_state.json"
    state: Dict[str, str] = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    tweet_ids_file = out_dir / "tweet_ids.txt"
    prev_tweet_id: Optional[str] = None

    for idx, s in enumerate(shards):
        key = str(s["id"])
        if key in state:
            prev_tweet_id = state[key]
            print(f"[SKIP] shard_{s['id']:03d} already uploaded -> tweet {prev_tweet_id}")
            continue

        mp4_path = out_dir / s["video"]
        if not mp4_path.exists():
            raise FileNotFoundError(f"Missing MP4: {mp4_path}")

        print(f"\n=== Uploading Shard {idx + 1}/{total}: {mp4_path.name} ===", flush=True)
        media_id = upload_video_chunked(auth, mp4_path)

        if idx == 0:
            text = (
                "VideoShardsLLM — Qwen3-1.7B Weight Storage Thread\n\n"
                f"These {total} videos store the complete 4-bit neural weights of Qwen3-1.7B "
                "encoded into H.264 Luma blocks with 25% Reed-Solomon FEC.\n\n"
                f"Shard 01/{total:02d}"
            )
        else:
            text = f"Shard {idx + 1:02d}/{total:02d}"

        tweet_id = post_tweet(auth, text, media_id=media_id, reply_to_id=prev_tweet_id)
        prev_tweet_id = tweet_id
        state[key] = tweet_id
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

        # Keep tweet_ids.txt in sync
        ordered_lines = [
            f"https://x.com/i/status/{state[str(sh['id'])]}"
            for sh in shards
            if str(sh["id"]) in state
        ]
        tweet_ids_file.write_text("\n".join(ordered_lines) + "\n", encoding="utf-8")
        print(f"  [POSTED] shard_{s['id']:03d} -> https://x.com/i/status/{tweet_id}", flush=True)

        if idx + 1 < total:
            time.sleep(args.delay_sec)

    print(f"\n[DONE] All {total}/{total} shards uploaded to X! Saved -> {tweet_ids_file}")


if __name__ == "__main__":
    main()
