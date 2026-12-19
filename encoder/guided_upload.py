"""
Zero-Error Guided X Upload Assistant (100% Free — No X API needed).

For each shard (000..027):
  1. Copies the exact tweet text to your Windows clipboard (just Ctrl+V in X).
  2. Opens Windows Explorer with ONLY that exact MP4 file highlighted (just drag & drop).
  3. Validates the pasted Tweet URL (no duplicates, valid tweet ID) and saves immediately
     to encoder/output/<profile>/tweet_ids.txt so you can stop & resume anytime.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Dict

TWEET_ID_RE = re.compile(r"(\d{10,25})")


def copy_to_clipboard(text: str) -> None:
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value $input"],
        input=text.encode("utf-8"),
        check=False,
    )


def reveal_in_explorer(file_path: Path) -> None:
    subprocess.Popen(["explorer.exe", f"/select,{file_path}"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-error guided X video uploader.")
    parser.add_argument("--profile", choices=["dev", "prod"], default="prod")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "output" / args.profile
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    shards = manifest["shards"]
    total = len(shards)

    state_path = out_dir / "guided_state.json"
    state: Dict[str, str] = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    tweet_ids_file = out_dir / "tweet_ids.txt"
    used_ids = set(state.values())

    print("=" * 64)
    print(f"  VideoShardsLLM — Zero-Error Upload Assistant ({args.profile.upper()}, {total} shards)")
    print("  Istedigin zaman Ctrl+C ile durdurup kaldigin yerden devam edebilirsin.")
    print("=" * 64)

    for idx, s in enumerate(shards):
        key = str(s["id"])
        if key in state:
            continue

        mp4_path = out_dir / s["video"]
        if idx == 0:
            tweet_text = (
                "🎬 VideoShardsLLM — Qwen3-1.7B Weight Storage Thread\n\n"
                f"These {total} videos aren't random static. They store the complete 4-bit "
                "neural weights of Qwen3-1.7B encoded into H.264 Luma blocks with 25% "
                "Reed-Solomon error correction.\n\n"
                f"Shard 01/{total:02d} ↓"
            )
        else:
            tweet_text = f"Shard {idx + 1:02d}/{total:02d}"

        copy_to_clipboard(tweet_text)
        reveal_in_explorer(mp4_path)

        print(f"\n>>> [{idx + 1}/{total}] SIRADAKI VIDEO: {mp4_path.name}")
        print("  1) Tweet metni PANONA KOPYALANDI -> X'te Ctrl+V yap.")
        if idx == 0:
            print("  2) Secili olan shard_000.mp4 dosyasini X'e surukle-birak ve Post'a bas.")
        else:
            prev_tid = state.get(str(shards[idx - 1]["id"]), "")
            print(f"  2) Onceki tweet'e (status/{prev_tid}) REPLY at, secili {mp4_path.name} dosyasini surukle-birak.")

        while True:
            raw = input("  3) Paylastigin bu tweet'in linkini yapistir + Enter: ").strip()
            m = TWEET_ID_RE.search(raw)
            if not m:
                print("     [!] Gecerli bir X tweet linki veya ID bulunamadi, tekrar yapistir.")
                continue
            tid = m.group(1)
            if tid in used_ids:
                print(f"     [!] Bu tweet ID ({tid}) zaten daha onceki bir shard icin kaydedilmis! Yeni tweet'in linkini yapistir.")
                continue
            state[key] = tid
            used_ids.add(tid)
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            ordered = [
                f"https://x.com/i/status/{state[str(sh['id'])]}"
                for sh in shards
                if str(sh["id"]) in state
            ]
            tweet_ids_file.write_text("\n".join(ordered) + "\n", encoding="utf-8")
            print(f"     [OK] Shard {idx + 1}/{total} kaydedildi! ({len(state)}/{total} tamam)")
            break

    print("\n" + "=" * 64)
    print(f"  TEBRIKLER! Tum {total}/{total} video kaydedildi -> {tweet_ids_file}")
    print("  Simdi bana 'bitti' yaz, manifest.json'i aninda baglayayim!")
    print("=" * 64)


if __name__ == "__main__":
    main()
