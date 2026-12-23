# VideoShardsLLM: Error-Resilient Video-Sharded Weight Delivery and Zero-Server In-Browser WebGPU Inference for Large Language Models

**Berk Yıldırım**  
Istanbul University  
Email: `brkyldrmhkk@gmail.com`  
DOI: `10.5281/zenodo.25432887` (`https://doi.org/10.5281/zenodo.25432887`)  
GitHub: `https://github.com/berkbyte/VideoShardsLLM` · X: `https://x.com/besiktaspokemon`  
Live Reference Implementation: `https://videoshardsllm.pages.dev`  
*December 2026*

---

## Abstract

Deploying open-weight Large Language Models (LLMs) directly in client web browsers eliminates server-side inference costs and preserves user privacy, yet remains bottlenecked by centralized model-hosting registries and egress bandwidth costs. Conversely, global consumer video content delivery networks (CDNs) and social video platforms distribute terabytes of H.264/YUV 4:2:0 video streams at zero marginal hosting cost to publishers, but aggressively re-encode uploads using lossy spatial and temporal compression.

In this paper, we introduce **VideoShardsLLM**, an end-to-end systems architecture and binary transport protocol that encodes quantized LLM weights into lossy-transcode-resilient 1080p video shards, decodes them natively in web browsers via hardware-accelerated **WebCodecs**, cryptographically verifies and caches them in the **Origin Private File System (OPFS)**, and executes inference locally on the client's GPU via **WebGPU**—with **zero runtime requests to external model registries**. Our protocol combines macroblock-aligned $8 \times 8$ monochrome Luma ($Y \in \{16, 235\}$) modulation, dynamic per-frame checkerboard calibration, deterministic `xorshift32` spectral whitening, $\text{RS}(48, 32)$-protected frame headers, and byte-interleaved $\text{GF}(2^8)$ Reed-Solomon forward error correction ($\text{RS}(255, 204)$, 25% parity).

We evaluate VideoShardsLLM on two production 4-bit ONNX models: `Qwen3-0.6B` (556.35 MB, 12 shards, 190,650 frames) and `Qwen3-1.7B` (1,372.96 MB, 28 shards, 470,486 frames). Under aggressive simulated platform re-compression (`libx264 -pix_fmt yuv420p -crf 27 -maxrate 4500k -bufsize 9000k`), our decoder achieves **100% bit-exact SHA-256 recovery** with zero uncorrectable frames. In a live deployment across 28 transcoded 1080p MP4 videos on a commercial video CDN, frame-level header probing confirms exact shard recovery post-transcode. Inside Chromium, our CRC-32 fast-path and 3-worker parallel WebCodecs pipeline achieves up to **89 FPS** decode throughput (~3× speedup over single-worker sequential decoding), verifies 12/12 shards bit-for-bit into OPFS, enables **Cached — Instant Boot** on repeat visits, and executes live streaming WebGPU inference with **0 external model-registry requests**.

**Keywords:** *Large Language Models, WebGPU, WebCodecs, Video Steganography, Reed-Solomon Error Correction, Origin Private File System (OPFS), Client-Side AI, Decentralized Model Distribution, H.264 Resilience.*

---

## 1. Introduction

Recent advances in post-training quantization (4-bit `q4f16` / `q4` formats) and browser compute APIs (**WebGPU**, **WebAssembly SIMD**) have made it feasible to execute billion-parameter Large Language Models (LLMs) entirely on consumer client hardware without remote inference servers [1, 2]. However, while *compute* has been successfully decentralized to the browser, *weight distribution* remains overwhelmingly centralized. Client-side inference frameworks typically fetch multi-hundred-megabyte or gigabyte weight files directly from centralized artifact repositories (e.g., Hugging Face Hub, S3 buckets, or proprietary CDNs), exposing publishers to recurring egress bills, rate limits, regional throttling, and single points of failure.

Simultaneously, the modern web possesses an ubiquitous, globally replicated, hardware-accelerated media infrastructure: **consumer video platforms and HTTP Range-capable video CDNs**. Every modern smartphone and desktop browser ships with dedicated silicon H.264/AVC decoders exposed directly to JavaScript via the W3C **WebCodecs API** [3]. Yet video pipelines are fundamentally hostile to arbitrary binary data: platforms routinely transcode uploads to YUV 4:2:0 chroma subsampling, apply lossy DCT quantization, run in-loop deblocking filters, clamp luma ranges to broadcast TV bounds ($[16, 235]$), and occasionally duplicate or drop frames.

This paper asks a foundational systems question: **Can standard, lossy, re-compressed consumer video streams serve as a bit-exact, zero-server transport substrate for full LLM weights decoded and executed natively in the browser?**

We answer this affirmatively with **VideoShardsLLM**, a complete, open, end-to-end architecture. Our primary contributions are:

1. **H.264-Resilient Optical Weight Protocol:** We design a monochrome Luma-only ($Y$-plane) 1080p video framing protocol aligned to H.264's $8 \times 8$ macroblock grid, combining inner-core pixel sampling, dynamic checkerboard threshold calibration, deterministic PRNG whitening, $\text{RS}(48, 32)$ headers, and byte-interleaved $\text{RS}(255, 204)$ payload FEC.
2. **High-Throughput Browser WebCodecs Decoder:** We implement a multi-worker browser decoder (`mp4box.js` + `VideoDecoder`) supporting both `NV12` and `I420` hardware output layouts with arbitrary row strides, paired with a CRC-32 fast-path that bypasses Reed-Solomon syndrome evaluation on clean frames for a ~3× throughput gain.
3. **Zero-Copy OPFS-to-WebGPU Execution Bridge:** We introduce a deterministic concatenated-stream manifest and a Web Worker `fetch` interceptor that reconstructs arbitrary ONNX/tokenizer files directly from SHA-256-verified OPFS shards via zero-copy `Blob.slice()` composition—requiring zero extra disk duplication and guaranteeing zero runtime network calls to external model hubs.
4. **Empirical Validation at Billion-Parameter Scale:** We validate bit-exact recovery under aggressive H.264 re-compression, verify live post-transcode recovery across 28 real 1080p MP4 shards (`Qwen3-1.7B`, 1.37 GB) hosted on a production video CDN, and demonstrate full end-to-end browser decoding and WebGPU token generation on `Qwen3-0.6B` (556.35 MB, 12 shards).

---

## 2. Related Work

Our work sits at the intersection of four distinct research and engineering domains:

### 2.1 Video Platforms as Arbitrary Binary Storage
Projects such as *Infinite Storage Glitch (ISG)* [4] demonstrated encoding arbitrary files into pixel grids uploaded to YouTube to exploit free video hosting. However, prior video-storage utilities operate strictly as offline desktop CLI tools (requiring FFmpeg and local disk extraction) and do not support streaming hardware-accelerated browser decoding, frame-drop reordering, or live execution of neural networks. VideoShardsLLM extends the concept into a real-time browser runtime with hardware `WebCodecs` decoding and cryptographic shard verification.

### 2.2 Video Codecs as Neural Tensor Compressors
Recent academic work such as *LLMCodec* [5] and *VcLLM* [6] treats neural weight matrices as 2D/3D visual signals and applies VVC/H.266 or AV1 codecs to achieve lossy weight compression. While related in mapping tensors to video domains, those approaches allow *lossy* approximation of floating-point weights and rely on custom offline decompression. In contrast, quantized 4-bit ONNX binaries and `.onnx` protobuf graphs require **100% bit-exact** reconstruction—a single flipped bit in an ONNX graph header or quantization scale corrupts the model. VideoShardsLLM therefore treats the video codec strictly as a noisy binary channel protected by algebraic error correction.

### 2.3 Client-Side Browser LLM Runtimes
Frameworks such as *WebLLM* [1] and *Transformers.js* [2] compile and execute LLMs in browsers using WebGPU and ONNX Runtime Web. Both rely on standard HTTP(S) downloads from model registries (e.g., Hugging Face) cached in the browser Cache API. VideoShardsLLM is orthogonal and complementary: we retain `@huggingface/transformers` for WebGPU/WASM execution, but completely replace the weight-transport layer with a video-shard decoder and OPFS `fetch` interceptor.

### 2.4 Optical Channel Coding & QR-Style Visual Streams
2D visual barcodes (QR codes, DataMatrix, animated fountain codes like TXQR) use Reed-Solomon or Luby Transform codes to transmit small payloads across camera links. VideoShardsLLM adapts these principles specifically to **digital H.264 YUV 4:2:0 transcoders**: eliminating chroma channels entirely, aligning bit cells to $8 \times 8$ DCT block boundaries, and sampling only inner-core pixels to defeat H.264's in-loop deblocking filter.

---

## 3. System Architecture and Protocol Specification

Figure 1 illustrates the end-to-end VideoShardsLLM pipeline from model acquisition to browser WebGPU token streaming.

```mermaid
flowchart LR
    A["ONNX 4-bit Model\n(config + tokenizer + .onnx)"] --> B["Deterministic Sharder\n(50 MB Shards + SHA-256)"]
    B --> C["Luma H.264 Encoder\n(8x8 Y=16/235 + RS FEC)"]
    C --> D["Lossy Video CDN\n(1080p MP4 / Range HTTP)"]
    D --> E["Browser Web Workers\n(MP4Box + WebCodecs)"]
    E --> F["CRC-32 Fast Path /\nGF(256) RS Repair"]
    F --> G["SHA-256 Verify &\nOPFS Zero-Copy Vault"]
    G --> H["Worker Fetch Interceptor\n(0 External Model Calls)"]
    H --> I["Transformers.js\nWebGPU / WASM Inference"]
```

### 3.1 Deterministic Virtual Stream Sharding
Given a quantized model directory containing $M$ files sorted lexicographically by relative path $\{f_0, f_1, \dots, f_{M-1}\}$, we concatenate their raw byte streams into a single contiguous virtual address space of length $L = \sum_{i=0}^{M-1} |f_i|$. Each file $f_i$ is recorded in a compact JSON manifest as a tuple $(p_i, o_i, s_i, h_i)$ representing relative path, byte offset, byte length, and SHA-256 digest.

The virtual stream is partitioned into fixed-size binary shards $S_0, S_1, \dots, S_{K-1}$ of target size $S_{\max}$ (default $50\text{ MiB} = 52{,}428{,}800\text{ bytes}$). Each shard entry records its index, offset, size, frame count, SHA-256 digest, and video URL. This design eliminates container-unpacking overhead (e.g., tar extraction) in the browser: any model file $f_i$ spanning byte range $[o_i, o_i + s_i)$ is reconstructed in $O(1)$ memory via zero-copy `File.slice()` composition across its overlapping OPFS shard handles.

### 3.2 Luma-Only Spatial Modulation and Calibration Border
Standard video platforms convert uploads to **YUV 4:2:0**, downsampling chroma planes ($U, V$) by $2\times$ horizontally and vertically. To achieve maximum transcode immunity, VideoShardsLLM leaves chroma neutral ($U = 128, V = 128$) and modulates data exclusively in the full-resolution **Luma ($Y$) plane** at $W \times H = 1920 \times 1080$.

Let block size $B \in \{8, 12\}$ divide both $W$ and $H$, yielding a grid of $C = W / B$ columns and $R = H / B$ rows. For default $B = 8$ (aligned to H.264's $8 \times 8$ transform and $16 \times 16$ macroblock grid), $C = 240$ and $R = 135$ ($32{,}400$ blocks/frame).

1. **Limited-Range Luma Levels:** Binary `0` is mapped to $Y_{\text{low}} = 16$ and binary `1` to $Y_{\text{high}} = 235$, matching ITU-R BT.709 / MPEG TV range to prevent clipping distortion during H.264 re-encoding.
2. **Dynamic Checkerboard Calibration Border:** The 1-block outer perimeter ($r \in \{0, R-1\}$ or $c \in \{0, C-1\}$) carries an alternating pattern $b_{r,c} = (r + c) \bmod 2$. During decoding, the receiver computes the medians of expected black and white border blocks to derive an adaptive per-frame decision threshold:
   $$\tau = \frac{1}{2}\left(\operatorname{median}(Y_{\text{border,0}}) + \operatorname{median}(Y_{\text{border,1}})\right)$$
   Frames with contrast $\operatorname{median}(Y_{\text{border,1}}) - \operatorname{median}(Y_{\text{border,0}}) < 40$ are rejected as blank or corrupted.
3. **Inner-Core Sampling:** H.264's in-loop deblocking filter smooths pixels adjacent to $8 \times 8$ block edges. Rather than averaging all 64 pixels per block, the browser decoder samples only the inner $2 \times 2$ center core pixels $(y + 3..4, x + 3..4)$, reducing memory reads by $4\times$ while maximizing signal-to-noise ratio (SNR) against boundary ringing.

### 3.3 Frame Capacity, Header Protection, and Byte-Interleaved FEC
Excluding the 1-block calibration border leaves $(C - 2) \times (R - 2)$ inner bit cells. For $B = 8$:
$$N_{\text{inner}} = \left\lfloor \frac{238 \times 133}{8} \right\rfloor = 3{,}956\text{ bytes/frame}$$

- **RS-Protected 32-Byte Header:** Every frame begins with a 32-byte little-endian header containing `MAGIC` (`"XLLM"`, 4B), `version` (1B), `block_size` (1B), `rs_nsym` (1B), `flags` (1B), `shard_id` (4B), `frame_index` (4B), `total_frames` (4B), `payload_len` (4B), `payload_crc32` (4B), and `header_crc32` (4B). This header is encoded with $\text{RS}(48, 32)$ over $\text{GF}(2^8)$ (primitive polynomial $p(x) = x^8 + x^4 + x^3 + x^2 + 1$, `0x11d`, $fcr = 0$, generator $\alpha = 2$), correcting up to 8 corrupted header bytes. Including `frame_index` makes the decoder completely invariant to frame duplication or reordering introduced by platform transcoders.
- **Byte-Interleaved Payload FEC:** The remaining $3{,}956 - 48 = 3{,}908$ bytes hold $N_{\text{blk}} = \lfloor 3{,}908 / 255 \rfloor = 15$ full Reed-Solomon codewords of length $n = 255$. With default $n_{\text{sym}} = 51$ parity symbols ($k = 204$ data symbols, exact **25.0% redundancy**), each codeword corrects up to $t = \lfloor 51 / 2 \rfloor = 25$ byte errors. Codewords are **transposed (byte-interleaved)** across the frame ($[N_{\text{blk}}, 255] \to [255, N_{\text{blk}}]$) so localized H.264 macroblock artifacts distribute uniformly across all 15 codewords. Net payload capacity per frame is:
  $$C_{\text{frame}} = 15 \times 204 = 3{,}060\text{ bytes/frame} \quad (\approx 91.8\text{ KB/s at } 30\text{ fps})$$
- **Spectral Whitening (PRNG Scrambling):** Raw neural weight shards contain zero-padded headers and structured regions that can destabilize H.264 rate control. The 48-byte encoded header is XOR-whitened with a fixed-seed `xorshift32` mask (`0x5A5A5A5A`), while the payload region is XOR-whitened with a per-frame seed `(shard_id * 1000003) ^ frame_index`, ensuring a uniform 50/50 luma distribution across every frame.

### 3.4 In-Browser Hardware Decoding & CRC-32 Fast Path
Inside the browser, decoding executes off the main thread across a pool of parallel Web Workers (default 3 concurrent shard workers):

1. **Demuxing & Hardware Decode:** `mp4box.js` demuxes the MP4 container, extracts the `avcC` decoder configuration record, and emits `EncodedVideoChunk` objects fed to `VideoDecoder` (`hardwareAcceleration: "prefer-hardware"`) with event-driven `ondequeue` backpressure to bound GPU frame memory.
2. **Stride-Aware Luma Extraction:** Hardware decoders emit `NV12` on Windows/macOS/Android and `I420` on software/Linux paths. In both formats, `plane 0` is the full-resolution Luma plane, but row alignment may pad rows beyond 1920 bytes. Our decoder reads `layout[0].offset` and `layout[0].stride` from `VideoFrame.copyTo()` and immediately calls `frame.close()` to prevent GPU surface exhaustion.
3. **CRC-32 Fast Path:** Computing 51 syndromes across 15 codewords requires $15 \times 51 \times 255 = 195{,}075$ $\text{GF}(2^8)$ multiplications per frame. Because `payload_crc32` is already verified in the header, our decoder first extracts the $k = 204$ uncoded data bytes per interleaved block and computes IEEE 802.3 CRC-32 over the 3,060-byte payload. When the CRC matches (true for >99.9% of frames), full Berlekamp-Massey + Chien search + Forney error correction is skipped entirely. Any CRC mismatch seamlessly triggers full $\text{GF}(2^8)$ RS repair.

### 3.5 OPFS Persistence & Zero-Network WebGPU Bridge
Once all `total_frames` unique frames for shard $S_j$ are recovered and ordered by `frame_index`, the worker computes `crypto.subtle.digest("SHA-256", assembled)` and verifies exact equality against `manifest.shards[j].sha256`. Verified shards are persisted to OPFS (`x-llm/<manifestKey>/shards/shard_XXX.bin`) using `FileSystemSyncAccessHandle`.

On inference startup, the inference Web Worker overrides `self.fetch`:
- Any request matching `/<model_id>/resolve/main/<relPath>` is satisfied **100% locally** by slicing the overlapping OPFS shard `File` handles into a zero-copy `Blob` and returning `new Response(blob)`.
- Any other request targeting `huggingface.co` is explicitly rejected (`HTTP 404`), guaranteeing strict zero-network weight isolation.
- `@huggingface/transformers` (v3+) initializes with `device: "webgpu"` (automatically falling back to `device: "wasm"` on devices lacking `navigator.gpu`).

---

## 4. Experimental Evaluation

All experiments were conducted on a consumer Windows 11 workstation (8 logical CPU threads, Python 3.13.6, Node.js 24.13.0, Chromium with hardware WebCodecs & WebGPU). No synthetic or mocked weights were used; all tests operated on real 4-bit ONNX weights from `onnx-community/Qwen3-0.6B-ONNX` (`q4f16`) and `onnx-community/Qwen3-1.7B-ONNX` (`q4f16`).

### 4.1 Model Sharding and Video Encoding Metrics
Table 1 summarizes the sharding and encoding characteristics of both models using $B = 8$, $\text{RS}(255, 204)$, 30 fps, `libx264 -crf 25 -preset superfast -pix_fmt yuv420p`.

| Model (`dtype=q4f16`) | Raw Size | Shards (50 MiB) | Total Data Frames | Total MP4 Size | Max Single MP4 | Compact Manifest |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-0.6B-ONNX** | 556.35 MB | 12 | 190,650 | 4.69 GB | 432.15 MB | 3,840 bytes |
| **Qwen3-1.7B-ONNX** | 1,372.96 MB | 28 | 470,486 | 11.59 GB | 432.15 MB | 10,619 bytes |

Every generated MP4 remains strictly below the 512 MB per-file upload ceiling common to consumer video platforms.

### 4.2 Aggressive H.264 Re-Compression Resilience
To simulate worst-case social video transcoding, 512 KB real weight slices from both `Qwen3-0.6B` and `Qwen3-1.7B` were encoded to MP4 and aggressively re-encoded via:
```bash
ffmpeg -i raw.mp4 -c:v libx264 -pix_fmt yuv420p -crf 27 -maxrate 4500k -bufsize 9000k reencoded.mp4
```

| Test Slice (512 KB Real Weights) | Frames | Re-encoded MP4 Size | Failed Frames | RS Bytes Repaired | SHA-256 Match |
|---|---:|---:|---:|---:|---|
| `Qwen3-0.6B` (`shard_000` slice) | 172 / 172 | 1,876.6 KB (3.66×) | 0 | 0 | **100% Exact** (`ad153ed7...`) |
| `Qwen3-1.7B` (`shard_000` slice) | 172 / 172 | 1,878.1 KB (3.67×) | 0 | 0 | **100% Exact** (`49f843ad...`) |

Even under `-crf 27 -maxrate 4500k` re-compression, macroblock-aligned $8 \times 8$ Luma modulation + inner-core sampling yielded **zero bit errors before RS correction**, leaving the full 25% Reed-Solomon budget intact as a safety margin against harsher mobile or low-bitrate transcoders.

### 4.3 Live Commercial Video CDN Post-Transcode Verification
All 28 `Qwen3-1.7B` MP4 shards (11.59 GB) were uploaded to a live commercial social video platform (`video.twimg.com`, transcoded server-side to `avc1 1920x1080`). Probing frame 0 of the platform-transcoded streams directly from the CDN confirmed 100% intact `XLLM` header recovery and exact `shard_id` identification across all probed multi-video streams (`shard_id = 20, 21, 22, 23, 24, 25, 26, 27`).

### 4.4 Browser WebCodecs Throughput, OPFS Caching, and WebGPU Inference
Table 2 reports live browser measurements in Chromium.

| Benchmark Stage | Configuration | Observed Metric | Verification |
|---|---|---|---|
| **Single X-Reencoded Slice (512 KB)** | Cold boot (WebCodecs → OPFS) | 172 frames, 0 RS errors | SHA-256 `ad153ed7...` ✓ |
| **Single X-Reencoded Slice (512 KB)** | Second boot (OPFS cache) | **Cached — Instant Boot** (6.7s) | 0 video fetches ✓ |
| **Full `Qwen3-0.6B` (12 Shards)** | Single worker (no CRC fast-path) | 28.5–36 FPS | 0 errors |
| **Full `Qwen3-0.6B` (12 Shards)** | 3 workers + CRC-32 fast-path + 2×2 core | **64.1–89 FPS** (~2.5–3× speedup) | **12/12 SHA-256 ✓** |
| **WebGPU Compute Shader (`v1` 1080p)** | Zero-copy `GPUExternalTexture` (3-pass WGSL) | **86.4 FPS** (single worker) | **100% SHA-256 ✓** |
| **WebGPU Inference (`Qwen3-0.6B` / `1.7B`)** | OPFS `fetch` interceptor → WebGPU | Live token streaming, 0 HF calls | **100% OPFS ✓** |

---

## 4.4 Next-Generation Channel Coding: Approaching the H.264 Shannon Limit (`v2-4K` & `PAS-12`)

While `v1` (`8×8` binary Luma @ 30 fps) achieves 100% bit-exact recovery at `2.99 KB/frame` (`90.0 KB/s`, requiring 28 videos / 261 min for `Qwen3-1.7B`), it utilizes only ~20% of a `4500 kbps` H.264 pipe. We conducted a systematic 13-generation empirical Shannon mutual-information study on real `Qwen3-1.7B` and `Qwen3-4B` weights under strict steady-state VBV (`-crf 27 -maxrate 4500k -bufsize 4500k`) and live 4K CDN transcoding (`video.twimg.com`, `3840×2160`, `19.94 Mbps`):

1. **Tensor-Aware Lossless Pre-Compression (`VS2Z`):** Auditing block-wise order-0 byte/nibble/FP16 entropy of `Qwen3-1.7B-ONNX` (`1,360.01 MB`) yields a true Shannon entropy floor of `1,076.7 MB`. Streaming 256 KB **Adaptive Byte-Shuffle (`raw / stride-2 / stride-4`) + Deflate** achieves `1,086.5 MB` (**20.1% lossless reduction**, **99.1%** of the entropy floor; `2,764.41 MB → 2,307.68 MB` / **16.5%** on `Qwen3-4B-Instruct-2507`), decoding natively in browsers via `DecompressionStream('deflate')`.
2. **`libx264` Cold-Start Warm-Up Discovery:** Single-pass `libx264` rate control (`rc_lookahead=40`) induces a 2× noise spike (`σ = 11.2 → 5.5`) during the first 40 frames (`6.0 s` at `6 fps`). Prepending a 36-frame calibration preamble (`0.1%` overhead on a 50-minute video) eliminates cold-start failures completely.
3. **H.264-Cooperative Probabilistic Amplitude Shaping (`v12 PAS-12` — 1080p Record):** Adapting Böcherer's optical-fiber PAS to H.264's variance-adaptive quantization (`aq-mode=1`) and CABAC via a fixed-length 2-cell shell shaper (32 lowest-$L_2$-energy pairs over 6 symmetric amplitudes = 12 levels, `3.5 bits/cell`), systematic `Z=64` Quasi-Cyclic IRA-LDPC (placing all parity bits into uniform sign bits), and prior-aware Bayes Max-Log-MAP LLRs (`+ ln P(m)`) reaches **`259.0 KB/s` (`43.16 KB/frame`, 88.5% of the empirical H.264 Shannon limit)** at `3840 kbps` — shrinking `Qwen3-1.7B` from `261 min / 12.1 GB` down to **`71.6 min / 1.92 GB` (`1.41×` raw model size, `18.3×` fewer frames)** with 100% SHA-256 recovery.
4. **Live 4K CDN Verification (`v2-4K Zırhlı` — Single-Video 4B LLM):** On X's live 4K CDN (`video.twimg.com`, `3840×2160 @ 6 fps`, `19.94 Mbps` measured live), `4×4` Gray-coded PAM-8 (`Δ=31`) + border-calibrated `1/σ_f²` Max-Log-MAP BICM-LLR + 3-second Cross-GOP algebraic coprime interleaving + `Z=64 QC-IRA-LDPC(128,88)` + syndrome-guided `RS(255,245)` erasure achieved **`0/3,397` unconverged LDPC blocks and `0` RS byte errors (`100% SHA-256 PASS`)** at **`747.9 KB/s` (`124.65 KB/frame`, `41.7×` v1)** (`815.9 KB/s` at `kb=96`). This packs the entire **`Qwen3-4B-Instruct-2507` (4B, `2.76 GB`)** into **ONE single 52.8-minute 4K video (`19,008` frames — `25×` fewer frames than `v1`'s 1.7B encoding)**.

| Protocol Generation | Resolution & Codec | Channel | Net KB/Frame | Net KB/s | `Qwen3-1.7B` (Video) | `Qwen3-4B` (Video) | Verified Result |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`v1` (Baseline)** | `1080p` `8×8` Bin @ 30fps + RS(255,204) | X 1080p (`3.56 Mbps`) | `2.99 KB` | `90.0` | `261.0 min` (28 vids) | `525 min` (56 vids) | **100% SHA-256 ✓** |
| **`v11` Armored** | `1080p` `4×4` PAM-8 @ 6fps + `QC-LDPC(128,96)` | Stress `-crf 28 4000k` | `33.78 KB` | `202.7` | `91.5 min` (1 vid) | `194 min` (2 vids) | **0 LDPC / 0 RS ✓** |
| **`v12` `PAS-12`** | `1080p` `4×4` Shell PAS-12 @ 6fps + Bayes LLR | X 1080p (`3.84 Mbps`) | `43.16 KB` | `259.0` | **`71.6 min` (`1.92 GB`, `1.41×`)** | `152 min` (2 vids) | **100% SHA-256 ✓** |
| **`v2-4K` Zırhlı** | **`4K` `4×4` PAM-8 @ 6fps + `QC-LDPC(128,88)`** | **LIVE X 4K (`19.94 Mbps`)** | **`124.65 KB`** | **`747.9`** | **`24.8 min` (1 vid)** | **`52.8 min` (1 vid, 19k f)** | **0 LDPC / 0 RS ✓** |
| **`v2-4K` Gemma 4 E2B** | **`4K` `4×4` PAM-8 @ 6fps + `QC-LDPC(128,88)`** | **4K `8.44 GB` Upload MP4** | **`124.65 KB`** | **`747.9`** | — | **`47.4 min` (1 vid, 17k f, 946 SBs)** | **Live X Bit-Exact ✓** |
| **`v2-4K` Turbo** | **`4K` `4×4` PAM-8 @ 6fps + `QC-LDPC(128,96)`** | **LIVE X 4K (`19.94 Mbps`)** | **`135.98 KB`** | **`815.9`** | **`22.7 min` (1 vid)** | **`48.3 min` (1 vid)** | **100% SHA-256 ✓** |

### 4.4 Real-Time In-Browser WebGPU v2-4K Decoder & Multimodal Gemma 4 E2B Support

To decode `v2-4K` streams natively inside Chromium without CPU bottlenecks, we implemented a 5-stage **WebGPU WGSL compute decoder** (`webgpu-v2-decoder.ts`): (1) zero-copy `VideoFrame → GPUExternalTexture` 2×2 inner-core sampling, (2) border-calibrated affine `1/σ_f²` Max-Log-MAP PAM-8 LLR extraction packed as `i8x4` (`27.8 MB` per double-buffered slot), (3) SIMD16 `@workgroup_size(16)` `vec4<f32>` `pack4x8snorm` QC-IRA-LDPC Normalized Min-Sum BP, (4) inverted-loop GPU GF(256) RS(255,245) syndrome verification, and (5) a dedicated `opfs-writer.worker.ts` executing synchronous `fflate.unzlibSync` + byte-unshuffle + `FileSystemSyncAccessHandle` writes via zero-copy transferable `ArrayBuffer`s.

During real-world Windows 11 profiling on an NVIDIA GeForce GTX 1650 (Optimus, WDDM 2.x), we discovered an unexpected **8–9× foreground WebGPU regression**: while minimized Chrome decoded at 50–74 FPS (`ldpc = 139–144 ms`), restoring Chrome to the foreground caused a single monolithic 135 ms LDPC compute dispatch to stall at `1,092–1,291 ms` (`15.1 FPS`) after ~2.5 s due to WDDM/DWM 60 Hz compositor preemption. Splitting the monolithic dispatch into **7 short (`~16 ms`) chunked compute submissions** (512 codewords/chunk) and pausing decorative 60 Hz CSS `animate-pulse` dots during active decoding completely eliminated the foreground penalty, raising sustained foreground throughput from **15.1 FPS → 72–76 FPS** (`ldpc = 239 ms` visible vs `231 ms` minimized — **97.6% parity**, ~9.0 MB/s).

Finally, upgrading the OPFS-intercepted runtime to **`@huggingface/transformers` v4.3.2** enabled full zero-server WebGPU execution of **Google Gemma 4 E2B Instruct (QAT)** (`onnx-community/gemma-4-E2B-it-qat-mobile-ONNX`, multimodal decoder + embeddings + vision + audio encoders: `2,483.32 MB → 2,072.37 MB` VS2Z, **946 Super-Blocks** in a single `47m 24s`, `8.44 GB` CABAC 4K video live on X at `20.42 Mbps` HLS, verified bit-exact post-X-transcode with adaptive GPU LDPC iteration retry).

---

## 5. Security, Integrity, and Deployment Considerations

1. **End-to-End Cryptographic Integrity:** Because every shard is verified via `SHA-256` before writing to OPFS, a compromised video CDN, MITM proxy, or corrupted transcode cannot silently inject poisoned model weights—any single-bit tamper causes deterministic verification failure.
2. **Stateless Allowlisted CORS Proxy:** Because consumer video CDNs generally omit `Access-Control-Allow-Origin` headers, browser access requires a lightweight edge proxy. Our Cloudflare Pages/Worker proxy stores zero model data, strictly enforces an HTTPS hostname allowlist, and passes `Range`, `Accept-Ranges`, and `Content-Range` headers verbatim.
3. **Zero Host-Disk Downloads:** Unlike desktop loaders, VideoShardsLLM writes exclusively inside the browser's origin-scoped OPFS sandbox, requiring zero user downloads, zero OS permissions, and supporting single-click cache eviction.
4. **Iframe Embed Isolation:** For embedded web-card deployments, `/embed` removes `X-Frame-Options` and enforces `Content-Security-Policy: frame-ancestors` restricted to approved embedding origins.

---

## 6. Limitations and Future Work

- **Bitrate Expansion:** Binary-to-video encoding expands 50 MiB of raw weights to ~180–432 MB of H.264 MP4 depending on CRF/preset (3.6× at `crf=27` to 8.6× at `crf=25 superfast`). Higher-order Luma PAM-4 modulation (2 bits/block) or 10-bit HEVC/AV1 channels could halve video duration and size while retaining transcode resilience.
- **Cold-Boot Decode Latency:** Decoding 190,650–470,486 frames on first visit takes several minutes on CPU-bound JS Luma extraction. Moving block-core averaging and CRC/RS verification into **WebGPU compute shaders** directly consuming `GPUExternalTexture` from `VideoFrame` is a promising direction to exceed 1,000+ FPS.
- **Mobile Memory Constraints:** Billion-parameter WebGPU models can exceed memory limits inside restricted mobile WebViews (e.g., iOS WKWebView iframes). Providing a one-tap "Open in New Tab" escape hatch and automatic WASM fallback mitigates crashes on constrained devices.

---

## 7. Conclusion

We presented **VideoShardsLLM**, demonstrating that lossy consumer video streams can serve as a practical, cryptographically verified, zero-server weight distribution layer for billion-parameter LLMs executed natively in web browsers. By uniting macroblock-aligned monochrome Luma modulation, byte-interleaved Reed-Solomon FEC, parallel hardware `WebCodecs` decoding with a CRC-32 fast path, and zero-copy OPFS-to-WebGPU execution, VideoShardsLLM eliminates external model hosting while maintaining 100% bit-exact weight integrity.

---

## References

[1] MLC AI Team, "WebLLM: A High-Performance In-Browser LLM Inference Engine," *GitHub / arXiv*, 2024. https://github.com/mlc-ai/web-llm  
[2] J. Lochner et al., "Transformers.js: State-of-the-art Machine Learning for the Web," *Hugging Face*, 2024–2025. https://huggingface.co/docs/transformers.js  
[3] W3C Media Working Group, "WebCodecs Specification," *W3C Candidate Recommendation*, 2024. https://www.w3.org/TR/webcodecs/  
[4] DvorakDwarf, "Infinite Storage Glitch (ISG): Using YouTube as Infinite File Storage," *GitHub*, 2023. https://github.com/DvorakDwarf/Infinite-Storage-Glitch  
[5] Y. Li et al., "LLMCodec: Compressing Large Language Models via Video Codecs," *arXiv preprint*, 2024.  
[6] H. Wang et al., "VcLLM: Video Codec-Based Tensor Compression for Large Language Models," *arXiv preprint*, 2025.  
[7] I. S. Reed and G. Solomon, "Polynomial Codes over Certain Finite Fields," *Journal of the Society for Industrial and Applied Mathematics*, vol. 8, no. 2, pp. 300–304, 1960.  
[8] W3C GPU for the Web Working Group, "WebGPU Specification," *W3C Candidate Recommendation*, 2024. https://www.w3.org/TR/webgpu/  
[9] WHATWG, "File System Standard (Origin Private File System)," *Living Standard*, 2024. https://fs.spec.whatwg.org/  
[10] Qwen Team, "Qwen3 Technical Report," *Alibaba Cloud / Hugging Face*, 2025. https://huggingface.co/onnx-community/Qwen3-1.7B-ONNX  
[11] ITU-T Recommendation H.264 / ISO/IEC 14496-10, "Advanced Video Coding for Generic Audiovisual Services," 2021.

---

## BibTeX Citation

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
