# VideoShardsLLM

**Error-Resilient Video-Sharded Weight Delivery & Zero-Server In-Browser WebGPU Inference for Large Language Models**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25432887.svg)](https://doi.org/10.5281/zenodo.25432887)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-videoshardsllm.pages.dev-2563EB?style=flat-square)](https://videoshardsllm.pages.dev)
[![Paper](https://img.shields.io/badge/Paper-alphaXiv-FF5A36?style=flat-square)](https://www.alphaxiv.org/abs/2612.videoshardsllm)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669?style=flat-square)](./LICENSE)
[![Creator](https://img.shields.io/badge/X-@besiktaspokemon-12141A?style=flat-square)](https://x.com/besiktaspokemon)

**VideoShardsLLM** stores the complete quantized neural weights of billion-parameter LLMs (**`Qwen3-4B-Instruct-2507`** in **ONE single 52.8-minute 4K video**, **Google `Gemma 4 E2B Instruct (QAT)`** in **ONE single 47.4-minute 4K video** with `v2-4K`, or **`Qwen3-1.7B`** across 1080p shards with `v1`) inside standard H.264 MP4 videos on X, decodes them natively in the browser at **72–76 FPS** via hardware-accelerated **WebCodecs + chunked WebGPU WGSL QC-IRA-LDPC**, repairs & verifies every byte bit-for-bit into **OPFS**, and runs inference directly on the user's GPU via **WebGPU (`@huggingface/transformers` v4)** — with **zero external model servers, zero installs, and zero runtime requests to Hugging Face**.

---

## Protocol Evolution (`v1` → `v12 PAS-12` → `v2-4K`)

| Protocol | Codec & FEC | Channel | Net KB/Frame | Net KB/s | `Qwen3-1.7B` | `Qwen3-4B-Instruct` | Verification |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`v1` (1080p)** | `8×8` Binary @ 30fps + RS(255,204) + WebGPU Shader | X 1080p (`3.56 Mbps`) | `2.99 KB` | `90.0` | `261 min` (28 vids) | `525 min` (56 vids) | **100% SHA-256 ✓** |
| **`v12 PAS-12` (1080p)** | `4×4` Shell PAS-12 @ 6fps + Bayes LLR + `Z=64 QC-LDPC` + `VS2Z` | X 1080p (`3.84 Mbps`) | `43.16 KB` | `259.0` | **`71.6 min` (`1.92 GB`, `1.41×`)** | `152 min` (2 vids) | **100% SHA-256 ✓** |
| **`v2-4K Zırhlı` (4K)** | **`4×4` Gray PAM-8 @ 6fps + `Z=64 QC-LDPC(128,88)` + RS(255,245) + `VS2Z`** | **LIVE X 4K (`19.94 Mbps`)** | **`124.65 KB`** (`41.7×`!) | **`747.9`** | **`24.8 min` (1 vid)** | **`52.8 min` (1 vid, 19k frames)** | **0 LDPC / 0 RS ✓** |

---

## Architecture

```
ONNX 4-bit Weights (Qwen3-4B-Instruct-2507 / Qwen3-1.7B)
  └─▶ VS2Z Streaming Adaptive Byte-Shuffle (raw/s2/s4) + Deflate (~16.5–20.1% lossless reduction)
        └─▶ v2-4K: 3840×2160 @ 6fps 4×4 Gray PAM-8 + 3s Cross-GOP Interleaving + Z=64 QC-IRA-LDPC + RS(255,245)
              └─▶ Any Lossy H.264 Video CDN (Live-Verified on X 4K video.twimg.com @ 19.94 Mbps!)
                    └─▶ Browser Web Workers: mp4box.js + Hardware WebCodecs VideoDecoder
                          └─▶ Border-Calibrated BICM-LLR + QC-LDPC + Syndrome-Erasure RS + Native Deflate → OPFS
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
- **Real-Time WebGPU v2-4K Decoder (`72–76 FPS` Foreground):** Zero-copy `importExternalTexture` + 7×16 ms WDDM-friendly chunked SIMD16 QC-IRA-LDPC WGSL shaders + GPU RS syndrome verification + dedicated `opfs-writer.worker.ts` — eliminating 8–9× Windows foreground WebGPU throttling (`15.1 FPS → 72–76 FPS`, 97.6% parity with minimized throughput) and delivering **Cached — Instant Boot** via OPFS with **0 runtime requests to `huggingface.co`**.
- **Multimodal Google Gemma 4 E2B Support:** Full `onnx-community/gemma-4-E2B-it-qat-mobile-ONNX` (`2.42 GiB → 2.02 GiB` VS2Z) encoded into **one single 47m 24s 4K video** (`946` Super-Blocks, `8.44 GB` upload MP4, live on X: `2135858378761273791`) and executed locally via `@huggingface/transformers` v4 (`Gemma4ForConditionalGeneration`).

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
