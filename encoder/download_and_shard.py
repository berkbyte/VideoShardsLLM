"""
Download 4-bit ONNX WebGPU model weights from Hugging Face and split them
into deterministic binary shards with SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

from huggingface_hub import HfApi, hf_hub_download

PROFILES = {
    "prod": [
        "onnx-community/Qwen3-1.7B-ONNX",
        "onnx-community/Qwen2.5-1.5B-Instruct-ONNX",
    ],
    "dev": [
        "onnx-community/Qwen3-0.6B-ONNX",
        "onnx-community/Qwen2.5-0.5B-Instruct-ONNX",
    ],
}

# Preferred 4-bit WebGPU ONNX variants in priority order
PREFERRED_DTYPES = ["q4f16", "q4"]

BASE_CONFIG_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
]


def resolve_model_repo(profile: str) -> Tuple[str, str, List[str]]:
    """
    Verify Hugging Face repos for the profile and pick the first one that has
    q4f16 or q4 ONNX weights. Returns (repo_id, dtype, files_to_download).
    """
    api = HfApi()
    candidates = PROFILES[profile]
    last_err = None

    for repo_id in candidates:
        try:
            repo_files = api.list_repo_files(repo_id=repo_id)
        except Exception as exc:
            print(f"[warn] Could not inspect {repo_id}: {exc}")
            last_err = exc
            continue

        file_set = set(repo_files)
        chosen_dtype = None
        onnx_files: List[str] = []

        for dtype in PREFERRED_DTYPES:
            model_name = f"onnx/model_{dtype}.onnx"
            if model_name in file_set:
                chosen_dtype = dtype
                onnx_files.append(model_name)
                # Include any external data files (e.g. model_q4f16.onnx_data, model_q4f16.onnx_data_1, ...)
                prefix = f"onnx/model_{dtype}.onnx_data"
                for f in sorted(repo_files):
                    if f == prefix or f.startswith(prefix + "_"):
                        onnx_files.append(f)
                break

        if chosen_dtype and onnx_files:
            selected = [f for f in BASE_CONFIG_FILES if f in file_set] + onnx_files
            print(f"[ok] Selected {repo_id} (dtype={chosen_dtype}, {len(selected)} files)")
            return repo_id, chosen_dtype, selected
        else:
            print(f"[warn] {repo_id} does not contain q4f16 or q4 ONNX weights; trying fallback...")

    raise RuntimeError(f"No suitable ONNX model found for profile '{profile}'. Last error: {last_err}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_model(repo_id: str, files: List[str], dest_dir: Path) -> List[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_paths: List[Path] = []
    for rel_path in files:
        print(f"  [download] {repo_id}/{rel_path}")
        local_file = hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            local_dir=str(dest_dir),
        )
        local_paths.append(Path(local_file))
    return local_paths


def shard_model_files(
    model_dir: Path,
    rel_files: List[str],
    shards_dir: Path,
    shard_size_bytes: int,
    repo_id: str,
    dtype: str,
    profile: str,
) -> Dict:
    shards_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale shard files
    for old in shards_dir.glob("shard_*.bin"):
        old.unlink()

    sorted_files = sorted(rel_files)
    file_entries = []
    total_offset = 0
    for rel in sorted_files:
        p = model_dir / rel
        size = p.stat().st_size
        file_entries.append(
            {
                "path": rel.replace("\\", "/"),
                "size": size,
                "offset": total_offset,
                "sha256": sha256_file(p),
            }
        )
        total_offset += size

    # Stream-concatenate files into fixed-size shard_XXX.bin files
    shard_entries = []
    shard_id = 0
    current_hasher = hashlib.sha256()
    current_written = 0
    shard_offset = 0
    shard_path = shards_dir / f"shard_{shard_id:03d}.bin"
    shard_fp = shard_path.open("wb")

    def finalize_shard():
        nonlocal shard_id, current_hasher, current_written, shard_offset, shard_path, shard_fp
        shard_fp.close()
        shard_entries.append(
            {
                "id": shard_id,
                "filename": shard_path.name,
                "offset": shard_offset,
                "size": current_written,
                "sha256": current_hasher.hexdigest(),
            }
        )
        shard_offset += current_written
        shard_id += 1
        current_hasher = hashlib.sha256()
        current_written = 0

    for entry in file_entries:
        src_path = model_dir / entry["path"]
        with src_path.open("rb") as src:
            while True:
                remaining_in_shard = shard_size_bytes - current_written
                if remaining_in_shard == 0:
                    finalize_shard()
                    shard_path = shards_dir / f"shard_{shard_id:03d}.bin"
                    shard_fp = shard_path.open("wb")
                    remaining_in_shard = shard_size_bytes

                chunk = src.read(min(1024 * 1024, remaining_in_shard))
                if not chunk:
                    break
                shard_fp.write(chunk)
                current_hasher.update(chunk)
                current_written += len(chunk)

    if current_written > 0:
        finalize_shard()
    else:
        shard_fp.close()
        if shard_path.exists():
            shard_path.unlink()

    plan = {
        "profile": profile,
        "model_id": repo_id,
        "dtype": dtype,
        "total_bytes": total_offset,
        "shard_size_bytes": shard_size_bytes,
        "files": file_entries,
        "shards": shard_entries,
    }
    plan_path = shards_dir / "shard_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(
        f"[ok] Created {len(shard_entries)} shard(s) totaling {total_offset / (1024*1024):.2f} MB -> {plan_path}"
    )
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download ONNX WebGPU model and split into deterministic shards."
    )
    parser.add_argument(
        "--profile",
        choices=["dev", "prod"],
        default="dev",
        help="Model profile: dev (0.6B) or prod (1.7B)",
    )
    parser.add_argument(
        "--shard-size-mb",
        type=float,
        default=50.0,
        help="Target shard size in MiB (default: 50)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models",
    )
    parser.add_argument(
        "--shards-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "shards",
    )
    args = parser.parse_args()

    repo_id, dtype, files = resolve_model_repo(args.profile)
    safe_name = repo_id.replace("/", "__")
    model_dir = args.models_dir / safe_name
    download_model(repo_id, files, model_dir)

    shard_size_bytes = max(4096, int(args.shard_size_mb * 1024 * 1024))
    out_shards_dir = args.shards_dir / args.profile
    shard_model_files(
        model_dir=model_dir,
        rel_files=files,
        shards_dir=out_shards_dir,
        shard_size_bytes=shard_size_bytes,
        repo_id=repo_id,
        dtype=dtype,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
