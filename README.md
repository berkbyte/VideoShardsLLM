# VideoShardsLLM

**Error-Resilient Video-Sharded Weight Delivery & Zero-Server In-Browser WebGPU Inference for Large Language Models**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25432887.svg)](https://doi.org/10.5281/zenodo.25432887)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-videoshardsllm.pages.dev-2563EB?style=flat-square)](https://videoshardsllm.pages.dev)
[![Paper](https://img.shields.io/badge/Paper-Markdown%20%7C%20LaTeX-FF5A36?style=flat-square)](./paper/VideoShardsLLM_Paper.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669?style=flat-square)](./LICENSE)
[![Creator](https://img.shields.io/badge/X-@besiktaspokemon-12141A?style=flat-square)](https://x.com/besiktaspokemon)

**VideoShardsLLM** stores the complete 4-bit neural weights of a billion-parameter LLM (`Qwen3-1.7B-ONNX`) inside standard 1080p H.264 MP4 videos, decodes them natively in the browser via hardware-accelerated **WebCodecs**, repairs & verifies every shard bit-for-bit with **Reed-Solomon FEC + SHA-256** into **OPFS**, and runs inference directly on the user's GPU via **WebGPU** — with **zero external model servers, zero installs, and zero runtime requests to Hugging Face**.

---

## Architecture

```
ONNX 4-bit Weights (Qwen3-1.7B / Qwen3-0.6B)
  └─▶ Deterministic 50 MiB Sharding + SHA-256 Manifest
        └─▶ 1080p Luma-Only (Y=16/235) 8×8 Blocks + Checkerboard Calibration + 25% RS(255,204) FEC
              └─▶ Any Lossy H.264 Video CDN (e.g., X / YouTube / MP4 Range HTTP)
                    └─▶ Browser Web Workers: mp4box.js + Hardware WebCodecs VideoDecoder
                          └─▶ CRC-32 Fast Path / GF(256) RS Repair + SHA-256 → OPFS Zero-Copy Vault
                                └─▶ Worker fetch() Interceptor → @huggingface/transformers (WebGPU / WASM)
```

---

## Monorepo Structure

| Directory | Description |
|---|---|
| [`encoder/`](./encoder) | Python + NumPy + FFmpeg + Reed-Solomon encoder, model downloader/sharder (`dev` 0.6B & `prod` 1.7B), aggressive H.264 roundtrip test (`test_x_roundtrip.py`), and tweet-to-manifest linker. |
| [`proxy/`](./proxy) | Stateless Cloudflare Worker CORS & HTTP Range proxy (strict hostname allowlist) + local mock dev server. |
| [`web/`](./web) | Next.js App Router + TypeScript + WebCodecs + OPFS + `@huggingface/transformers` WebGPU runner + Cloudflare Pages Functions (`/proxy`, `/api/tweet`, `/card/[manifestId]`). |
| [`paper/`](./paper) | Academic manuscript in [Markdown](./paper/VideoShardsLLM_Paper.md) and Overleaf/arXiv-ready 2-column [LaTeX](./paper/VideoShardsLLM_Paper.tex). |

---

## Quick Start

### 1. Encode & Verify H.264 Resilience (`encoder/`)
```bash
python -m venv encoder/.venv
encoder/.venv/Scripts/pip install -r encoder/requirements.txt

# Download & shard Qwen3-0.6B (dev) or Qwen3-1.7B (prod)
encoder/.venv/Scripts/python encoder/download_and_shard.py --profile dev --shard-size-mb 50

# Mandatory aggressive H.264 re-compression roundtrip test (crf=27, maxrate=4500k)
encoder/.venv/Scripts/python encoder/test_x_roundtrip.py --slice-kb 512

# Encode all shards to 1080p H.264 MP4s
encoder/.venv/Scripts/python encoder/encode_shards.py --profile dev --crf 25 --preset superfast
```

### 2. Run Locally (`proxy/` + `web/`)
```bash
# Terminal 1: Local CORS + Range mock server
cd proxy && npm install && npm run dev-server

# Terminal 2: Next.js WebCodecs + WebGPU UI
cd web && npm install && npm run dev
```

---

## Empirical Highlights

- **100% Bit-Exact Recovery** under aggressive `libx264 -pix_fmt yuv420p -crf 27 -maxrate 4500k -bufsize 9000k` re-compression (`0` failed frames, `0` RS errors on both `Qwen3-0.6B` and `Qwen3-1.7B`).
- **Live CDN Verification:** All 28 `Qwen3-1.7B` 1080p MP4 shards (1.37 GB raw / 11.59 GB MP4) uploaded to `video.twimg.com` and verified post-transcode via frame-0 `shard_id` probing.
- **Browser Throughput:** Up to **89 FPS** parallel WebCodecs decoding (3 workers + CRC-32 fast-path + 2×2 center-core Luma sampling), **Cached — Instant Boot** via OPFS, and **0 runtime requests to `huggingface.co`**.

---

## Citation

If you build on or reference this work, please cite:

```bibtex
@misc{yildirim2026videoshardsllm,
  title         = {VideoShardsLLM: Error-Resilient Video-Sharded Weight Delivery and Zero-Server In-Browser WebGPU Inference for Large Language Models},
  author        = {Y{\i}ld{\i}r{\i}m, Berk},
  year          = {2026},
  month         = {December},
  publisher     = {Zenodo},
  doi           = {10.5281/zenodo.25432887},
  url           = {https://doi.org/10.5281/zenodo.25432887}
}
```
