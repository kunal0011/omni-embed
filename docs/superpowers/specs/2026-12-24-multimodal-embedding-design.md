# OmniEmbed: 4-Modality Production Embedding Model Design

**Date:** 2026-12-24
**Status:** Draft (pending user approval)
**Target Workspace:** `/Users/kunalkumar/Desktop/embedding-model`

---

## 1. Intent & Why

Build, train, evaluate, productionize, and publish an open-source **4-modality embedding model** (**Text, Image, Video, Audio**) to **Hugging Face Hub** using a **Google Colab Ultra (A100)** GPU.

Most open embedding models either cover only text, cover only image+text, or rely on 3B–35B omni-VLM backbones that are too expensive to train on a single GPU and too slow/large for cost-effective production vector search. This project targets the practical sweet spot: a **~420M-parameter unified embedding model** that maps text, images, videos, and audio into a single **1024-dimensional Matryoshka space** with native **1-bit binary quantization** (32× smaller storage, 128 bytes/vector), giving developers a fast, drop-in cross-modal retrieval model on Hugging Face.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Unified 4-modality vector space:** Any-to-any retrieval across Text, Image, Video, and Audio (e.g., text→video, text→audio, image→audio, audio→video, text→image, text→text).
- **Flexible dimensions (Matryoshka Representation Learning):** Native `1024`-dim output truncatable to `512`, `256`, and `128` dims at inference time with graceful accuracy degradation.
- **Native Binary & Int8 Quantization:** Quantization-Aware Training (QAT) via Straight-Through Estimator (STE) so `binary` (1-bit packed, 128 B at 1024-dim) and `int8` (1024 B) embeddings retain high recall, supporting fast Hamming retrieval + float/int8 rescoring.
- **Colab Ultra A100 trainable:** Full training pipeline runs reliably on a single A100 (40GB or 80GB) using `bf16`, `GradCache`, HF dataset streaming (`streaming=True`), and resumable checkpointing to Google Drive / Hugging Face Hub.
- **Production-ready Hugging Face release:** Published repo with `safetensors` weights, `AutoModel`/`AutoProcessor` (`trust_remote_code=True`), `sentence-transformers` compatibility, ONNX export for CPU/edge serving, reproducible evaluation benchmarks, and a complete Model Card.

### Non-Goals
- **Generative capabilities:** This model only produces embeddings; it does not generate text, images, audio, or video.
- **Deeply interleaved multi-input queries in v1:** Each `.encode()` call embeds one modality at a time (or video + its own audio track). Composed multi-input instruction queries (e.g., "find a video like this image but with this text edit") are out of scope for v1.
- **Multi-node distributed pretraining:** Training is explicitly designed for a single A100 GPU (though PyTorch DDP compatibility is clean to keep).
- **Custom C++/CUDA kernels:** Standard PyTorch (`SDPA` / `torch.compile`) and ONNX Runtime are sufficient.

### Anti-Goals (Failure Modes to Avoid)
- **Colab session data loss:** Training without frequent resumable checkpoints to persistent storage (Drive/HF Hub) is unacceptable.
- **Disk exhaustion on Colab:** Downloading terabytes of raw video/audio datasets locally instead of streaming or sharded WebDataset caching will crash Colab runtimes.
- **Catastrophic forgetting of the text/image anchor:** Unfreezing the vision-language backbone too aggressively in Stage 1 will destroy zero-shot image-text quality.
- **Unverified HF release:** Publishing weights without automated cross-modal retrieval benchmarks (float32 vs. binary across all Matryoshka dimensions) and an end-to-end `from_pretrained()` smoke test.

---

## 3. Constraints & Delivery Boundary

- **Delivery Boundary (Architect's Call):** Because the A100 GPU lives in the user's Google Colab Ultra account while development runs locally, this project delivers the **complete, unit-tested Python package (`src/omni_embed/`), YAML configs, dataset preflight validator, and ready-to-run Google Colab Ultra notebooks (`notebooks/`)** that execute Stage 1 training, Stage 2 Binary QAT, calibration, evaluation, ONNX export, and Hugging Face Hub publishing. Local CI/tests verify every component end-to-end on CPU with tiny synthetic/mock fixtures; the user runs the 12–20h GPU training and final Hub push directly in Colab Ultra.
- **Compute:** Single Google Colab Ultra A100 GPU (40GB or 80GB VRAM, `bf16` supported, high-RAM CPU host, ephemeral local disk ~200GB, session timeouts up to ~24h).
- **Data source:** Public Hugging Face datasets accessible via `datasets` (`streaming=True` / Parquet / WebDataset). No proprietary or paywalled datasets.
- **Licensing:** All base backbones and published code/weights must use permissive open licenses compatible with public Hugging Face release (Apache 2.0 / MIT).
  - `google/siglip2-base-patch16-224`: Apache 2.0
  - `laion/clap-htsat-unfused`: Apache 2.0 / MIT (verify exact license metadata on HF during implementation)
- **Packaging:** Model must load cleanly via `transformers` (`AutoModel.from_pretrained(..., trust_remote_code=True)`) and a `sentence-transformers` v5.4+ compatible wrapper without requiring custom forks of either library.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Verdict |
| :--- | :--- | :--- | :--- |
| **A. Language-Anchored Multi-Tower (Picked)** | Use `SigLIP 2 Base` (text+image) as semantic anchor; add a lightweight `TemporalVideoAdapter` sharing the vision tower + `CLAP HTSAT` audio encoder; train unified 1024-dim Matryoshka + Binary QAT projection heads in 2 stages with GradCache. | Best retrieval quality per GPU-hour; fast ~420M param production model; trains cleanly on 1× A100. Doesn't natively support arbitrary interleaved queries in v1. | **Selected** |
| **B. Unified Omni-VLM via QLoRA** | Convert a 3B–7B omni-modal transformer (VLM2Vec / Jina v4–v5 style) with 4-bit QLoRA + GradCache into a 2048-dim embedding model. | Supports interleaved multimodal queries, but ~10× slower/heavier to train on 1× A100 and much costlier to serve in production. | Rejected |
| **C. Random-Init Compact 4-Tower** | Train ~100M-param custom ViT + video + audio + text encoders from random weights on curated HF subsets. | 100% original weights, zero backbone dependencies, but far weaker real-world retrieval accuracy due to single-GPU data ceiling. | Rejected |

**Decision:** User selected **Approach A** targeting **Colab Ultra A100**.

---

## 5. System Architecture & Technical Design

### 5.1 Model Architecture (~420M Total Parameters)

All four modalities map into a single shared hypersphere $\mathbb{R}^{1024}$:

```text
Text  ──▶ SigLIP 2 Text Encoder (768) ──────────────────▶ TextProj  (768→1024) ──┐
Image ──▶ SigLIP 2 Vision Encoder (768) ────────────────▶ ImageProj (768→1024) ──┼─▶ L2 Norm ─▶ [128, 256, 512, 1024]
Video ──▶ SigLIP 2 Vision (T frames) ─▶ TemporalAdapter ─▶ VideoProj (768→1024) ──┤              │
Audio ──▶ CLAP HTSAT Audio Encoder (768) ───────────────▶ AudioProj (768→1024) ──┘              ▼
                                                                                     Float32 / Int8 / 1-bit Binary
```

1. **Text Tower:** `google/siglip2-base-patch16-224` text encoder (`hidden_size=768`, multilingual SentencePiece tokenizer, `max_length=64`).
2. **Image Tower:** `google/siglip2-base-patch16-224` vision encoder (`hidden_size=768`, `224×224`, `patch16`).
3. **Video Tower:** Shares the SigLIP 2 vision encoder across `T = 8` uniformly sampled frames (configurable at inference, e.g., 4–16 frames). Frame embeddings `[B, T, 768]` pass through a **TemporalVideoAdapter**:
   - Learnable temporal positional embeddings (`max_frames=32`)
   - 2-layer Transformer Encoder (`d_model=768`, `nhead=8`, `dim_feedforward=2048`, `dropout=0.1`, pre-LN)
   - Attention pooling head (`[B, T, 768] → [B, 768]`) with residual connection from mean-pooled frame features (initialized near identity so Stage 1 starts from strong zero-shot frame-average semantics!).
   - Optional audio-visual fusion *(Architect's Call)*: when `fuse_audio=True` is passed at inference on a video with an audio track, combine the projected video and audio embeddings via a **user-configurable fixed blend weight** (`audio_weight: float = 0.3`: `normalize((1 - audio_weight) * v_emb + audio_weight * a_emb)`). Making this fixed rather than learned in v1 avoids requiring synchronized audio-video training datasets and keeps single-modality-to-text training clean.
4. **Audio Tower:** `laion/clap-htsat-unfused` audio encoder (`audio_model`, HTSAT-tiny, 48 kHz input, up to 10s mel-spectrogram, 768-dim pooled pre-projection features).
5. **Unified Projection Heads (4× `ModalityProjectionHead`):**
   - Architecture per modality: `Linear(768, 1024) → GELU → LayerNorm(1024) → Linear(1024, 1024) + Linear_skip(768, 1024)` followed by L2 normalization.
   - Rationale: Keeps the projection expressive enough to align audio/video distributions to the SigLIP 2 text anchor while preserving residual flow for Matryoshka ordering.

### 5.2 Embedding Dimension & Quantization Design

- **Full Dimension:** **`1024`** (chosen over 768 and 2048 because it is power-of-2 bit-aligned for SIMD/POPCNT Hamming distance, halves cleanly for Matryoshka nesting, and gives extra capacity for 4 modalities without doubling vector DB cost).
- **Matryoshka Nesting Dimensions:** **`[128, 256, 512, 1024]`**.
- **Output Precisions & Footprint:**

| Precision | 1024-dim Size | 512-dim Size | 256-dim Size | 128-dim Size | Compression vs FP32-1024 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `float32` | 4,096 B | 2,048 B | 1,024 B | 512 B | 1× |
| `int8` | 1,024 B | 512 B | 256 B | 128 B | 4× |
| `binary` (`ubinary` packed) | **128 B** | **64 B** | **32 B** | **16 B** | **32×** (to 256× at 128-dim) |

- **Binary & Int8 Quantization Contracts:**
  - **Binary (`precision="binary"` / `"ubinary"`):** During inference, `bits = (emb > 0).astype(np.uint8)` packed via `np.packbits(bits, axis=-1)`. During Stage 2 training (Binary QAT), apply Straight-Through Estimator (STE) with `tanh(β·z)` annealing (`β: 1 → 10`) into hard `sign(z) + (z - z.detach())` so gradients flow cleanly through binarization.
  - **Int8 (`precision="int8"`, Architect's Call):** Because L2-normalized 1024-dim vectors have typical coordinate magnitudes $\sim 1/\sqrt{1024} \approx 0.03$, naive `round(emb * 127)` collapses values into `[-4, 4]`. Instead, compute **post-training corpus-calibrated per-dimension `[p0.5, p99.5]` ranges** on a 4,096-sample mixed-modality calibration split after Stage 2 and store `int8_ranges` (`[2, 1024]`) directly in `config.json`. Both PyTorch and ONNX inference apply this saved affine calibration statelessly.

### 5.3 Loss Function & Training Strategy

- **Base Contrastive Objective (SigLIP Sigmoid Loss):**
  - Pairwise binary cross-entropy over the $B \times B$ similarity matrix with learnable temperature `logit_scale` (initialized to `log(10.0)`) and learnable `logit_bias` (initialized to `-10.0`).
  - Why SigLIP loss over InfoNCE softmax? Naturally decoupled across pairs, more stable under mixed-modality batches, and performs well across varying batch sizes.
- **Matryoshka + Binary QAT Composite Loss:**
  $$\mathcal{L} = \sum_{d \in \{128, 256, 512, 1024\}} w_d \left( \mathcal{L}_{\text{siglip}}(u_{:d}, v_{:d}) + \lambda_{\text{bin}} \cdot \mathcal{L}_{\text{siglip}}(\text{STE}(u_{:d}), \text{STE}(v_{:d})) \right)$$
  with uniform weights $w_d = 1.0$, $\lambda_{\text{bin}} = 0.0$ in Stage 1, and $\lambda_{\text{bin}} = 0.5$ in Stage 2.
- **GradCache for Large Effective Batches on 1× A100:**
  - Micro-batch size: `64` (video) / `128` (image, audio, text) in `bf16` with gradient checkpointing.
  - Virtual batch size via GradCache: **`1024`–`2048`** per modality step, giving thousands of in-batch negatives without OOM.
- **Two-Stage Training Curriculum:**
  - **Stage 1 — Modality Alignment (Anchor Frozen):**
    - Frozen: SigLIP 2 text & vision backbones.
    - Trainable: 4× `ModalityProjectionHead`, `TemporalVideoAdapter`, CLAP audio encoder (full or top-half unfrozen).
    - Goal: Pull Video and Audio into the SigLIP 2 text anchor space and establish Matryoshka ordering (`[128, 256, 512, 1024]`) without degrading image/text semantics.
    - Target budget: ~15,000–25,000 optimizer steps (~6–10h on A100).
  - **Stage 2 — Joint LoRA Fine-Tuning + Binary QAT:**
    - Trainable: Add LoRA (`r=16, alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]`) to the SigLIP 2 text & vision anchor encoders; keep the compact ~31M CLAP HTSAT `audio_encoder`, projection heads, and `TemporalVideoAdapter` fully trainable.
    - Enable Binary QAT (`λ_bin = 0.5`) plus **Anchor Preservation Distillation** (`λ_distill = 0.2`, MSE/cosine loss keeping Stage 2 text embeddings close to frozen Stage 1 text anchor geometry so Image↔Text and Text↔Text semantics do not drift).
    - Goal: Tighten cross-modal alignment across all 4 modalities simultaneously and optimize the embedding geometry for 1-bit binary quantization.
    - Target budget: ~10,000–15,000 optimizer steps (~6–10h on A100).
    - Post-training: Merge LoRA weights into base encoders and run the `int8` calibration pass before exporting `model.safetensors` so inference has zero LoRA overhead.

### 5.4 Hugging Face Datasets (Streaming-First & Pluggable Registry)

All datasets are configured in a pluggable `configs/datasets.yaml` registry, loaded via Hugging Face `datasets` (`streaming=True`, Parquet/WebDataset — **no legacy dataset scripts and no multi-hundred-GB zip downloads**), and normalized into a unified schema `{"modality": str, "media": Any, "text": str}`.

**Fallback Policy *(Architect's Call)*:** Some popular HF mirrors use external URLs, large zip archives, or deprecated loading scripts. Before training starts, a preflight script (`omni-embed-check-data`) probes each configured dataset in streaming mode (5 samples) and verifies direct media decoding. If a listed default repo is unavailable or non-streamable, the registry supports drop-in substitution with any equivalent Parquet/WebDataset HF mirror (and records the exact resolved dataset IDs + revision SHAs in the published Model Card for full reproducibility):

| Modality Pair | Primary Streamable HF Candidates | Evaluation Benchmarks (Held-Out) |
| :--- | :--- | :--- |
| **Image ↔ Text** | `lmms-lab/COCO-Caption2017` (Parquet), `pixparse/cc3m-wds` (WebDataset), `allenai/pixmo-cap` (if URL-prefetch enabled) | `lmms-lab/flickr30k` (Parquet), COCO Karpathy test |
| **Video ↔ Text** | `friedrichor/MSR-VTT` (train Parquet), streamable WebDataset/Parquet video-caption shards (e.g., `ShareGPT4Video` / pre-sharded `OpenVid` subset) | `friedrichor/MSR-VTT` (1k-A test) |
| **Audio ↔ Text** | `OpenSound/AudioCaps` (Parquet), `CLAPv2/Clotho` (Parquet), `cvssp/WavCaps` (streamable Parquet subset) | `OpenSound/AudioCaps` (test), `CLAPv2/Clotho` (eval) |
| **Text ↔ Text** | `sentence-transformers/all-nli` (`pair-score` / `triplet` Parquet) | STS-B / anchor-drift check |

- **Batch Sampling Strategy:** Modality-homogeneous batches cycled round-robin (or weighted ratio, e.g., `30% video, 30% audio, 25% image, 15% text`) per GradCache step, so each forward pass cleanly computes dense within-modality contrast against the shared text anchor without padding waste.
- **Resilient Media Decoding:** Corrupted/missing URLs or decode errors in streamed video/audio shards are caught, logged, and skipped gracefully without crashing a Colab run.

### 5.5 Evaluation & Release Gates

Before publishing to Hugging Face, `03_evaluate_and_publish.ipynb` runs an automated evaluation suite measuring:
1. **Cross-Modal Retrieval (R@1, R@5, R@10, MRR)** for:
   - Image ↔ Text (Flickr30k, COCO)
   - Video ↔ Text (MSR-VTT 1k-A)
   - Audio ↔ Text (AudioCaps, Clotho)
2. **Matryoshka & Binary Degradation Matrix:** Every benchmark reported at `dim ∈ {1024, 512, 256, 128}` × `precision ∈ {float32, int8, binary}` + two-stage `binary→float32 rescore (top-100)`.
3. **Emergent Zero-Shot Alignment Check:** Audio ↔ Image / Audio ↔ Video retrieval sanity check (verifying that binding both to the text anchor aligns them to each other).
4. **Throughput & Memory Benchmark:** Latency (ms/item) and throughput (items/sec) on A100 GPU and CPU (PyTorch + ONNX), plus exact bytes/vector verification.

**Release Gate Policy *(Architect's Call)*:** The evaluation script checks soft quality thresholds and blocks automatic Hub push unless they pass (or the user explicitly sets `force_publish=True` after reviewing the generated report):
- Image ↔ Text R@1 anchor drift vs. base `google/siglip2-base-patch16-224`: **≤ 3.0 percentage points** drop.
- `binary-1024` retrieval retention vs. `float32-1024`: **≥ 85% relative R@5** (and **≥ 95%** with `binary → float32 top-100 rescore`).
- `float32-256` Matryoshka retention vs. `float32-1024`: **≥ 90% relative R@5**.
- Zero NaN/Inf embeddings and passing `from_pretrained()` roundtrip smoke test on all 4 modalities.

### 5.6 Productionization & Hugging Face Publishing

- **Repository Layout (Local & GitHub):**
  - `src/omni_embed/` — modular PyTorch architecture, losses, GradCache trainer, streaming data pipeline, calibration, evaluation, ONNX exporter, HF hub packager.
  - `configs/` — YAML configs for datasets (`datasets.yaml`), Stage 1, Stage 2, and smoke-test runs (A100-40GB and A100-80GB presets).
  - `notebooks/` — ready-to-run Google Colab Ultra notebooks (`01_train_stage1.ipynb`, `02_train_stage2_qat.ipynb`, `03_evaluate_and_publish.ipynb`) with Drive/HF checkpoint sync.
  - `tests/` — fast CPU unit tests (forward shapes, Matryoshka slicing, binary packing/Hamming equivalence, int8 calibration roundtrip, GradCache gradient equivalence against standard backprop, HF save/reload roundtrip).
- **Published Hugging Face Hub Artifact (`<hf_username>/omni-embed-v1`):**
  - `config.json` (including `int8_ranges`), `model.safetensors`, `preprocessor_config.json`, tokenizer files
  - `configuration_omni_embed.py`, `modeling_omni_embed.py`, `processing_omni_embed.py` (`AutoModel` / `AutoProcessor` with `trust_remote_code=True`) — **primary full 4-modality API** (`encode_text`, `encode_image`, `encode_video`, `encode_audio`, unified `encode(..., dim, precision, fuse_audio, audio_weight)`).
  - `modules.json` + custom `SentenceTransformer` v5.4+ module *(Architect's Call)*: exposes text, image, audio, and video encoding via `SentenceTransformer(..., trust_remote_code=True)` delegating to the same underlying `OmniEmbedModel` + `OmniEmbedProcessor`, with `AutoModel`/`AutoProcessor` documented as the primary API for advanced options (`fuse_audio`, `precision`).
  - `onnx/` — exported ONNX graphs for text, image, video, and audio encoders
  - `README.md` — full Hugging Face Model Card with benchmark tables, exact dataset IDs/revisions, quickstart code for all 4 modalities + binary/int8 quantization, architecture diagram, and Apache 2.0 license.

---

## 6. Decisions Made vs. Left to the Builder

### Decided by User / Confirmed in Design
- **Approach:** Approach A (Language-Anchored Multi-Tower with SigLIP 2 Base + Temporal Video Adapter + CLAP Audio Encoder).
- **Target Training Hardware:** Google Colab Ultra (A100).
- **Modalities:** Text, Image, Video, Audio.
- **Embedding Dimension:** 1024-dim full with Matryoshka `[128, 256, 512, 1024]`.
- **Quantization:** Float32 + Int8 + 1-bit Binary (with Binary QAT in Stage 2).
- **Objective:** Productionize and publish to Hugging Face Hub.

### Left to the Builder (Implementation Details)
- Exact Python package manager (`uv` / `pyproject.toml`) and dependency version pins.
- Internal module file boundaries and helper abstractions inside `src/omni_embed/`.
- Exact learning rate schedules, warmup step counts, weight decay, and exact `OpenVid-1M`/`WavCaps` shard sampling caps (tunable via YAML configs).
- Choice of video decoder backend (`decord` vs `av`/`torchcodec`) based on Colab A100 wheel compatibility.
- Exact HF repo name (`<hf_username>/omni-embed-v1`) — configured via CLI/env var at publish time.
- Optional Gradio Hugging Face Space demo script.
