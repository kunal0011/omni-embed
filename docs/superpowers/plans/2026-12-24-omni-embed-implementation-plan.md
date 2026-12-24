# OmniEmbed Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, unit-test, and package the complete `omni-embed` 4-modality (text, image, video, audio) Matryoshka + binary embedding training, evaluation, ONNX export, and Hugging Face publishing codebase with ready-to-run Google Colab Ultra (A100) notebooks.

**Architecture:** Language-anchored multi-tower model (~420M params) built on `google/siglip2-base-patch16-224` (text + image anchor), a 2-layer `TemporalVideoAdapter` sharing the SigLIP 2 vision tower across `T=8` frames, and `laion/clap-htsat-unfused` (audio encoder), each routed through a residual MLP projection head into a shared 1024-dim L2-normalized Matryoshka space (`[128, 256, 512, 1024]`). Trained in two stages on a single Colab Ultra A100 using SigLIP sigmoid loss, GradCache (virtual batch 1024–2048), Stage 2 LoRA + Binary QAT (STE) + anchor distillation, and post-training per-dimension `int8` calibration, then published to `kunal0011/omni-embed-v1` with `AutoModel`/`AutoProcessor`, `sentence-transformers` v5.4+ compatibility, and ONNX exports.

**Tech Stack:** Python 3.11+ (`uv`), PyTorch 2.4+, `transformers`, `datasets`, `peft`, `safetensors`, `sentence-transformers>=5.4`, `onnx`, `onnxruntime`, `av`, `soundfile`, `pillow`, `pyyaml`, `huggingface-hub`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-24-multimodal-embedding-design.md`

## Global Constraints

- **Target GitHub repo:** `kunal0011/omni-embed` (private).
- **Target Hugging Face Hub repo:** `kunal0011/omni-embed-v1` (private while training, `apache-2.0` license).
- **Backbones:** `google/siglip2-base-patch16-224` (768-dim) and `laion/clap-htsat-unfused` (768-dim pre-projection audio features, 48 kHz).
- **Embedding geometry:** Full dimension `1024`; Matryoshka nesting dims `[128, 256, 512, 1024]`; precisions `float32`, `int8` (corpus-calibrated `[p0.5, p99.5]` saved in `config.json`), and `binary` (`np.packbits`, 128 B at 1024-dim).
- **Video + Audio fusion:** Fixed user-configurable `audio_weight: float = 0.3` at inference when `fuse_audio=True` (not a learned gate).
- **Training hardware:** Single Google Colab Ultra A100 (40GB or 80GB VRAM, `bf16`, ephemeral ~200GB disk, streaming-first HF datasets, resumable checkpoints to Drive/HF Hub).
- **Release gates:** Image↔Text R@1 anchor drift ≤ 3.0 pp vs. base SigLIP 2; `binary-1024` R@5 ≥ 85% of `float32-1024` (≥ 95% with top-100 float32 rescore); `float32-256` R@5 ≥ 90% of `float32-1024`; zero NaNs/Infs; passing `from_pretrained()` roundtrip on all 4 modalities (overridable only via `force_publish=True`).
- **Unit test constraint:** All local `pytest` tests MUST run fast on CPU without downloading multi-GB weights or streaming remote datasets (use tiny synthetic configs and mocked streams).

## Review Focus

1. **Invalid Matryoshka dimension or unsupported precision** (e.g., `dim=300` or `precision="fp8"`) → raises `ValueError` naming allowed options rather than silently slicing or returning wrong dtype (pinned in Task 1).
2. **Uncalibrated `int8` inference** (`precision="int8"` when `int8_ranges is None`) → raises `RuntimeError` instructing caller to calibrate or load calibrated config instead of collapsing via naive `round(emb * 127)` (pinned in Task 1 & Task 2).
3. **Edge-case video frame counts** (`T=1` single-frame video or `T > max_video_frames=32`) → handled cleanly via uniform resampling/truncation without positional embedding index error (pinned in Task 2 & Task 3).
4. **Corrupted or unreadable media sample in a streamed HF shard** → caught, incremented in skip counter, and skipped without crashing training; raises `RuntimeError` only when consecutive skips exceed `max_consecutive_errors` (pinned in Task 5).
5. **Interrupted Colab checkpoint write / mid-run resume** → atomic checkpoint save (temp dir → rename) and deterministic resume restoring model weights, LoRA adapters, optimizer, scheduler, and `global_step` (pinned in Task 6).

---

## File Structure

- `pyproject.toml` — Package definition, dependencies, pytest config, CLI scripts.
- `src/omni_embed/__init__.py` — Public package exports.
- `src/omni_embed/quantization.py` — L2 norm, Matryoshka slicing, `BinaryQuantizerSTE`, `pack_binary`, `hamming_similarity`, `fit_int8_ranges`, `quantize_embeddings`.
- `src/omni_embed/configuration_omni_embed.py` — `OmniEmbedConfig(PretrainedConfig)`.
- `src/omni_embed/modeling_omni_embed.py` — `ModalityProjectionHead`, `TemporalVideoAdapter`, `OmniEmbedModel(PreTrainedModel)`.
- `src/omni_embed/processing_omni_embed.py` — `OmniEmbedProcessor` for text, image, video frames (+ optional audio), and audio waveforms.
- `src/omni_embed/losses.py` — `SigLIPLoss`, `MatryoshkaBinarySigLIPLoss`, `AnchorDistillationLoss`.
- `src/omni_embed/gradcache.py` — `GradCacheStep` for two-pass large-virtual-batch training.
- `src/omni_embed/data.py` — `DatasetRegistry`, resilient streaming loaders, round-robin modality batch sampler, `omni-embed-check-data` CLI.
- `src/omni_embed/trainer.py` — `OmniEmbedTrainer` (Stage 1, Stage 2 LoRA + QAT + distillation, atomic checkpoints, resume, `omni-embed-train` CLI).
- `src/omni_embed/evaluation.py` — Retrieval metrics, two-stage binary→float32 rescore, Matryoshka × precision matrix, latency/footprint benchmark, release gates, `omni-embed-eval` CLI.
- `src/omni_embed/export_and_publish.py` — ONNX exporter + ORT parity check, `sentence-transformers` v5.4+ wrapper (`st_omni_embed.py`), Model Card renderer, Hub publisher (`omni-embed-publish` CLI).
- `configs/` — `datasets.yaml`, `stage1_a100_40gb.yaml`, `stage1_a100_80gb.yaml`, `stage2_qat_a100.yaml`, `smoke_cpu.yaml`.
- `notebooks/` — `01_train_stage1.ipynb`, `02_train_stage2_qat.ipynb`, `03_evaluate_and_publish.ipynb`.
- `tests/` — Fast CPU unit test suite covering every module and all 5 Review Focus items.

---

### Task 1: Project Scaffolding & Quantization / Matryoshka Core

**Files:**
- Create: `pyproject.toml`
- Create: `src/omni_embed/__init__.py`
- Create: `src/omni_embed/quantization.py`
- Test: `tests/test_quantization.py`

**Interfaces:**
- Consumes: `torch`, `numpy`
- Produces:
  - `MATRYOSHKA_DIMS = (128, 256, 512, 1024)`
  - `SUPPORTED_PRECISIONS = ("float32", "int8", "binary", "ubinary")`
  - `truncate_and_normalize(embeddings: torch.Tensor, dim: int, allowed_dims: tuple[int, ...] = MATRYOSHKA_DIMS) -> torch.Tensor`
  - `BinaryQuantizerSTE.apply(x: torch.Tensor, beta: float | None = None) -> torch.Tensor`
  - `pack_binary(embeddings: np.ndarray) -> np.ndarray` (returns `uint8` array of shape `[..., dim // 8]`)
  - `hamming_similarity(query_bits: np.ndarray, corpus_bits: np.ndarray) -> np.ndarray` (returns float32 similarity in `[-1, 1]`)
  - `fit_int8_ranges(embeddings: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.5) -> np.ndarray` (returns float32 `[2, D]`)
  - `quantize_embeddings(embeddings: np.ndarray | torch.Tensor, dim: int = 1024, precision: str = "float32", int8_ranges: np.ndarray | None = None, allowed_dims: tuple[int, ...] = MATRYOSHKA_DIMS) -> np.ndarray`

- [ ] **Step 1: Initialize `pyproject.toml` and virtual environment with `uv`**

Create `pyproject.toml` with package `omni-embed` (`src/` layout), Python `>=3.11`, core dependencies (`torch`, `transformers`, `datasets`, `peft`, `safetensors`, `sentence-transformers`, `onnx`, `onnxruntime`, `av`, `soundfile`, `pillow`, `pyyaml`, `huggingface-hub`, `numpy`, `scipy`, `tqdm`), dev dependencies (`pytest`, `ruff`), and console scripts (`omni-embed-check-data`, `omni-embed-train`, `omni-embed-eval`, `omni-embed-publish`). Create minimal `src/omni_embed/__init__.py`.

Run: `uv venv && uv pip install -e ".[dev]"`
Expected: Virtual environment created and `omni-embed` installed editable with `pytest` available.

- [ ] **Step 2: Write the failing quantization & Matryoshka tests**

Create `tests/test_quantization.py`:
```python
import numpy as np
import pytest
import torch

from omni_embed.quantization import (
    BinaryQuantizerSTE,
    fit_int8_ranges,
    hamming_similarity,
    pack_binary,
    quantize_embeddings,
    truncate_and_normalize,
)


def test_truncate_and_normalize_all_matryoshka_dims():
    x = torch.randn(4, 1024)
    for d in (128, 256, 512, 1024):
        out = truncate_and_normalize(x, dim=d)
        assert out.shape == (4, d)
        norms = torch.linalg.norm(out, dim=-1)
        assert torch.allclose(norms, torch.ones(4), atol=1e-5)


def test_invalid_dim_and_precision_raise_value_error():
    x = np.random.randn(2, 1024).astype(np.float32)
    with pytest.raises(ValueError, match="128, 256, 512, 1024"):
        quantize_embeddings(x, dim=300, precision="float32")
    with pytest.raises(ValueError, match="float32"):
        quantize_embeddings(x, dim=1024, precision="fp8")


def test_binary_pack_footprint_and_hamming_ordering():
    rng = np.random.default_rng(42)
    base = rng.standard_normal((1, 1024)).astype(np.float32)
    close = base + 0.1 * rng.standard_normal((1, 1024)).astype(np.float32)
    far = -base
    q_bits = quantize_embeddings(base, dim=1024, precision="binary")
    c_bits = quantize_embeddings(np.vstack([close, far]), dim=1024, precision="binary")
    assert q_bits.dtype == np.uint8 and q_bits.shape == (1, 128)
    sims = hamming_similarity(q_bits, c_bits)
    assert sims.shape == (1, 2)
    assert sims[0, 0] > sims[0, 1]


def test_binary_ste_passes_gradients_and_outputs_unit_signs():
    x = torch.randn(8, 128, requires_grad=True)
    y = BinaryQuantizerSTE.apply(x, None)
    assert torch.all((y == 1.0) | (y == -1.0))
    y.sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(x))


def test_int8_requires_calibration_and_preserves_cosine_ranking():
    rng = np.random.default_rng(7)
    embs = rng.standard_normal((256, 1024)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=-1, keepdims=True)
    with pytest.raises(RuntimeError, match="int8_ranges"):
        quantize_embeddings(embs[:4], dim=1024, precision="int8", int8_ranges=None)
    ranges = fit_int8_ranges(embs)
    assert ranges.shape == (2, 1024)
    q = quantize_embeddings(embs[:16], dim=1024, precision="int8", int8_ranges=ranges)
    assert q.dtype == np.int8 and q.shape == (16, 1024)
    assert int(q.max()) > 50 and int(q.min()) < -50
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_quantization.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'omni_embed.quantization'`

- [ ] **Step 4: Implement `src/omni_embed/quantization.py`**

Implement `MATRYOSHKA_DIMS`, `SUPPORTED_PRECISIONS`, `truncate_and_normalize`, `BinaryQuantizerSTE` (hard `sign` when `beta is None`, soft `tanh(beta * x)` with STE when `beta` is provided; map exact `0` to `+1`), `pack_binary` (`np.packbits((x > 0).astype(np.uint8), axis=-1)`), `hamming_similarity` (XOR + lookup popcount table normalized to `1 - 2 * hamming / n_bits`), `fit_int8_ranges` (per-dimension `np.percentile(..., [low_pct, high_pct])` with `1e-6` minimum span guard), and `quantize_embeddings` (validates `dim` and `precision`, truncates + L2-normalizes first, then applies `float32`, calibrated affine `int8` clipped to `[-127, 127]`, or `binary`/`ubinary`).

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_quantization.py -v`
Expected: PASS (5 passed)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml src/omni_embed/__init__.py src/omni_embed/quantization.py tests/test_quantization.py
git commit -m "feat: scaffold omni-embed package and Matryoshka/binary/int8 quantization core"
```

---

### Task 2: OmniEmbed Config & 4-Modality Model Architecture

**Files:**
- Create: `src/omni_embed/configuration_omni_embed.py`
- Create: `src/omni_embed/modeling_omni_embed.py`
- Modify: `src/omni_embed/__init__.py`
- Test: `tests/test_modeling.py`

**Interfaces:**
- Consumes: `quantization.py` (`MATRYOSHKA_DIMS`, `truncate_and_normalize`, `quantize_embeddings`)
- Produces:
  - `OmniEmbedConfig(PretrainedConfig)` with fields `vision_text_backbone="google/siglip2-base-patch16-224"`, `audio_backbone="laion/clap-htsat-unfused"`, `backbone_dim=768`, `embed_dim=1024`, `matryoshka_dims=[128, 256, 512, 1024]`, `max_video_frames=32`, `default_video_frames=8`, `temporal_layers=2`, `temporal_heads=8`, `audio_sample_rate=48000`, `default_audio_weight=0.3`, `int8_ranges: list[list[float]] | None = None`, `init_from_pretrained: bool = True`, `use_tiny_test_backbones: bool = False`
  - `ModalityProjectionHead(in_dim: int, out_dim: int)`
  - `TemporalVideoAdapter(hidden_dim: int, max_frames: int = 32, num_layers: int = 2, num_heads: int = 8)`
  - `OmniEmbedModel(PreTrainedModel)` with methods:
    - `encode_text(input_ids, attention_mask=None) -> torch.Tensor` (`[B, 1024]`, L2-normalized)
    - `encode_image(pixel_values) -> torch.Tensor` (`[B, 1024]`, L2-normalized)
    - `encode_video(video_pixel_values, audio_features=None, fuse_audio=False, audio_weight=None) -> torch.Tensor` (`[B, 1024]`, L2-normalized)
    - `encode_audio(input_features, is_longer=None) -> torch.Tensor` (`[B, 1024]`, L2-normalized)
    - `encode(modality: str, inputs: dict[str, torch.Tensor], dim: int = 1024, precision: str = "float32", fuse_audio: bool = False, audio_weight: float | None = None) -> np.ndarray | torch.Tensor`
    - `freeze_anchor() -> None` (Stage 1)
    - `apply_stage2_lora(r: int = 16, alpha: int = 32, dropout: float = 0.05) -> None`
    - `merge_and_unload_lora() -> None`

- [ ] **Step 1: Write the failing model architecture tests**

Create `tests/test_modeling.py`:
```python
import numpy as np
import pytest
import torch

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.modeling_omni_embed import OmniEmbedModel, TemporalVideoAdapter


def _tiny_config() -> OmniEmbedConfig:
    return OmniEmbedConfig(
        backbone_dim=64,
        embed_dim=1024,
        matryoshka_dims=[128, 256, 512, 1024],
        temporal_layers=2,
        temporal_heads=4,
        max_video_frames=16,
        default_video_frames=4,
        init_from_pretrained=False,
        use_tiny_test_backbones=True,
    )


def test_all_four_modalities_output_normalized_1024_embeddings():
    model = OmniEmbedModel(_tiny_config()).eval()
    t = model.encode_text(torch.randint(0, 100, (2, 12)))
    i = model.encode_image(torch.randn(2, 3, 32, 32))
    v = model.encode_video(torch.randn(2, 4, 3, 32, 32))
    a = model.encode_audio(torch.randn(2, 1, 64, 64))
    for emb in (t, i, v, a):
        assert emb.shape == (2, 1024)
        assert torch.allclose(torch.linalg.norm(emb, dim=-1), torch.ones(2), atol=1e-5)


def test_video_adapter_handles_single_frame_and_exceeds_max_frames():
    adapter = TemporalVideoAdapter(hidden_dim=64, max_frames=8, num_layers=2, num_heads=4).eval()
    one_frame = adapter(torch.randn(2, 1, 64))
    long_video = adapter(torch.randn(2, 20, 64))
    assert one_frame.shape == (2, 64)
    assert long_video.shape == (2, 64)


def test_video_audio_fixed_blend_and_matryoshka_binary_api():
    model = OmniEmbedModel(_tiny_config()).eval()
    vid = torch.randn(2, 4, 3, 32, 32)
    aud = torch.randn(2, 1, 64, 64)
    v_only = model.encode_video(vid)
    v_fused = model.encode_video(vid, audio_features=aud, fuse_audio=True, audio_weight=0.3)
    assert not torch.allclose(v_only, v_fused)
    bits = model.encode("video", {"video_pixel_values": vid}, dim=512, precision="binary")
    assert isinstance(bits, np.ndarray) and bits.dtype == np.uint8 and bits.shape == (2, 64)


def test_save_and_reload_roundtrip(tmp_path):
    cfg = _tiny_config()
    cfg.int8_ranges = [[-0.2] * 1024, [0.2] * 1024]
    model = OmniEmbedModel(cfg).eval()
    model.save_pretrained(tmp_path)
    reloaded = OmniEmbedModel.from_pretrained(tmp_path).eval()
    x = torch.randint(0, 100, (2, 8))
    assert torch.allclose(model.encode_text(x), reloaded.encode_text(x), atol=1e-5)
    q = reloaded.encode("text", {"input_ids": x}, dim=256, precision="int8")
    assert q.dtype == np.int8 and q.shape == (2, 256)


def test_stage1_freeze_and_stage2_lora_merge():
    model = OmniEmbedModel(_tiny_config())
    model.freeze_anchor()
    assert not any(p.requires_grad for p in model.text_encoder.parameters())
    assert not any(p.requires_grad for p in model.vision_encoder.parameters())
    assert any(p.requires_grad for p in model.text_proj.parameters())
    assert any(p.requires_grad for p in model.video_adapter.parameters())
    assert any(p.requires_grad for p in model.audio_encoder.parameters())
    model.apply_stage2_lora(r=4, alpha=8)
    assert any(p.requires_grad for p in model.text_encoder.parameters())
    model.merge_and_unload_lora()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_modeling.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `configuration_omni_embed.py` and `modeling_omni_embed.py`**

- In `configuration_omni_embed.py`: define `OmniEmbedConfig(PretrainedConfig)` with `model_type = "omni_embed"` and `auto_map` pointing to `configuration_omni_embed.OmniEmbedConfig`, `modeling_omni_embed.OmniEmbedModel`, and `processing_omni_embed.OmniEmbedProcessor`.
- In `modeling_omni_embed.py`:
  - `ModalityProjectionHead`: `Linear(in, out) → GELU → LayerNorm(out) → Linear(out, out) + Linear_skip(in, out)`.
  - `TemporalVideoAdapter`: uniform subsampling if `T > max_frames`, learnable `pos_embed` (`[1, max_frames, D]`), 2-layer pre-LN `nn.TransformerEncoder`, attention pooling head with residual from `x.mean(dim=1)` scaled by learnable `gate` initialized to `0.0` (so Stage 1 starts at exact zero-shot mean pooling).
  - `OmniEmbedModel`: loads `SiglipModel` (`vision_model`, `text_model`) + `ClapAudioModel` when `use_tiny_test_backbones=False` (from pretrained if `init_from_pretrained=True` else from config), or tiny `nn.Module` encoders with `q_proj/k_proj/v_proj/out_proj` Linear layers when `use_tiny_test_backbones=True` so CPU tests run in < 1s.
  - Implement `freeze_anchor`, `apply_stage2_lora` (via `peft.get_peft_model` targeting `q_proj, k_proj, v_proj, out_proj`), and `merge_and_unload_lora`.
  - Update `src/omni_embed/__init__.py` exports.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_modeling.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add src/omni_embed/configuration_omni_embed.py src/omni_embed/modeling_omni_embed.py src/omni_embed/__init__.py tests/test_modeling.py
git commit -m "feat: add OmniEmbedConfig and 4-modality OmniEmbedModel with temporal adapter and LoRA hooks"
```

---

### Task 3: Unified Multimodal Processor

**Files:**
- Create: `src/omni_embed/processing_omni_embed.py`
- Modify: `src/omni_embed/__init__.py`
- Test: `tests/test_processor.py`

**Interfaces:**
- Consumes: `transformers` (`AutoTokenizer`, `AutoImageProcessor`, `AutoFeatureExtractor`), `av`, `soundfile`, `PIL.Image`
- Produces:
  - `sample_frame_indices(num_frames: int, target_frames: int) -> list[int]`
  - `load_video_frames(video_source: str | Path | list[Image.Image] | np.ndarray, num_frames: int = 8) -> tuple[list[Image.Image], np.ndarray | None]`
  - `load_audio_waveform(audio_source: str | Path | np.ndarray | dict, target_sr: int = 48000, max_seconds: float = 10.0) -> np.ndarray`
  - `OmniEmbedProcessor` with `__call__(text=None, images=None, videos=None, audios=None, num_frames: int = 8, extract_video_audio: bool = False, return_tensors: str = "pt") -> dict[str, torch.Tensor]`, `save_pretrained`, `from_pretrained`

- [ ] **Step 1: Write the failing processor tests**

Create `tests/test_processor.py`:
```python
import numpy as np
import soundfile as sf
import torch
from PIL import Image

from omni_embed.processing_omni_embed import (
    OmniEmbedProcessor,
    load_audio_waveform,
    load_video_frames,
    sample_frame_indices,
)


def test_sample_frame_indices_handles_short_and_long_videos():
    assert sample_frame_indices(1, 8) == [0] * 8
    assert sample_frame_indices(4, 8) == [0, 0, 1, 1, 2, 2, 3, 3]
    idx = sample_frame_indices(100, 8)
    assert len(idx) == 8 and idx[0] == 0 and idx[-1] == 99


def test_load_video_frames_from_pil_list():
    frames = [Image.new("RGB", (64, 64), color=(i * 20, 0, 0)) for i in range(3)]
    sampled, audio = load_video_frames(frames, num_frames=8)
    assert len(sampled) == 8 and audio is None


def test_load_audio_waveform_resamples_and_pads_or_crops(tmp_path):
    wav_path = tmp_path / "tone.wav"
    sr_in = 16000
    t = np.linspace(0, 1.0, sr_in, dtype=np.float32)
    sf.write(wav_path, np.sin(2 * np.pi * 440 * t), sr_in)
    wav = load_audio_waveform(wav_path, target_sr=48000, max_seconds=2.0)
    assert wav.dtype == np.float32 and wav.shape == (48000,)


def test_processor_unified_call_with_stub_backends():
    proc = OmniEmbedProcessor.create_stub(image_size=32, max_length=16, sample_rate=48000)
    out_t = proc(text=["a dog barking", "ocean waves"])
    assert out_t["input_ids"].shape == (2, 16)
    imgs = [Image.new("RGB", (48, 48)) for _ in range(2)]
    out_i = proc(images=imgs)
    assert out_i["pixel_values"].shape == (2, 3, 32, 32)
    out_v = proc(videos=[imgs, imgs], num_frames=4)
    assert out_v["video_pixel_values"].shape == (2, 4, 3, 32, 32)
    out_a = proc(audios=[np.zeros(48000, dtype=np.float32)])
    assert out_a["input_features"].ndim == 4 and out_a["input_features"].shape[0] == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_processor.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/omni_embed/processing_omni_embed.py`**

Implement `sample_frame_indices` (using `np.linspace(0, num_frames - 1, target_frames)`), `load_video_frames` (supports file path via `av.open`, list of PIL images, or `[T, H, W, 3]` numpy array; optionally decodes audio stream if `extract_video_audio=True`), `load_audio_waveform` (supports path via `soundfile`/`av`, HF audio dict `{"array", "sampling_rate"}`, or raw numpy array; mono mix + `scipy.signal.resample_poly` to `target_sr` + crop to `max_seconds`), and `OmniEmbedProcessor` (wraps SigLIP2 tokenizer/image processor + CLAP audio feature extractor, plus `create_stub()` for fast CPU tests).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_processor.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/omni_embed/processing_omni_embed.py src/omni_embed/__init__.py tests/test_processor.py
git commit -m "feat: add unified OmniEmbedProcessor for text, image, video, and audio"
```

---

### Task 4: Matryoshka Binary SigLIP Loss, Anchor Distillation & GradCache

**Files:**
- Create: `src/omni_embed/losses.py`
- Create: `src/omni_embed/gradcache.py`
- Test: `tests/test_losses_gradcache.py`

**Interfaces:**
- Consumes: `quantization.py` (`MATRYOSHKA_DIMS`, `truncate_and_normalize`, `BinaryQuantizerSTE`)
- Produces:
  - `SigLIPLoss(init_logit_scale: float = math.log(10.0), init_logit_bias: float = -10.0)`
  - `MatryoshkaBinarySigLIPLoss(matryoshka_dims=(128, 256, 512, 1024), binary_weight: float = 0.0, ste_beta: float | None = None)`
  - `AnchorDistillationLoss(weight: float = 0.2)`
  - `GradCacheStep(loss_fn: nn.Module, chunk_size: int)` with `step(encode_a_fn, encode_b_fn, batch_a: dict, batch_b: dict, distill_anchor_fn=None) -> tuple[float, dict[str, float]]`

- [ ] **Step 1: Write the failing loss & GradCache tests**

Create `tests/test_losses_gradcache.py`:
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_embed.gradcache import GradCacheStep
from omni_embed.losses import AnchorDistillationLoss, MatryoshkaBinarySigLIPLoss


def test_matryoshka_binary_siglip_loss_decreases_for_aligned_pairs():
    loss_fn = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(128, 256, 512, 1024), binary_weight=0.5)
    u = F.normalize(torch.randn(16, 1024), dim=-1)
    v_aligned = u.clone()
    v_random = F.normalize(torch.randn(16, 1024), dim=-1)
    loss_aligned = loss_fn(u, v_aligned)
    loss_random = loss_fn(u, v_random)
    assert loss_aligned.item() < loss_random.item()


def test_anchor_distillation_loss_zero_when_identical():
    distill = AnchorDistillationLoss(weight=0.2)
    z = F.normalize(torch.randn(8, 1024), dim=-1)
    assert torch.isclose(distill(z, z.detach()), torch.tensor(0.0), atol=1e-6)


def test_gradcache_matches_full_batch_gradients():
    torch.manual_seed(0)
    enc_a = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 1024))
    enc_b = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 1024))
    enc_a_gc = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 1024))
    enc_b_gc = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 1024))
    enc_a_gc.load_state_dict(enc_a.state_dict())
    enc_b_gc.load_state_dict(enc_b.state_dict())

    loss_fn = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(128, 256, 512, 1024), binary_weight=0.5)
    loss_fn_gc = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(128, 256, 512, 1024), binary_weight=0.5)
    loss_fn_gc.load_state_dict(loss_fn.state_dict())

    xa = torch.randn(16, 32)
    xb = torch.randn(16, 32)

    # Full-batch reference
    ua = F.normalize(enc_a(xa), dim=-1)
    ub = F.normalize(enc_b(xb), dim=-1)
    ref_loss = loss_fn(ua, ub)
    ref_loss.backward()

    # GradCache with chunk_size=4
    gc = GradCacheStep(loss_fn=loss_fn_gc, chunk_size=4)
    gc_loss, _ = gc.step(
        lambda b: F.normalize(enc_a_gc(b["x"]), dim=-1),
        lambda b: F.normalize(enc_b_gc(b["x"]), dim=-1),
        {"x": xa},
        {"x": xb},
    )
    assert abs(gc_loss - ref_loss.item()) < 1e-4
    for p1, p2 in zip(enc_a.parameters(), enc_a_gc.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)
    for p1, p2 in zip(enc_b.parameters(), enc_b_gc.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_losses_gradcache.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/omni_embed/losses.py` and `src/omni_embed/gradcache.py`**

- `SigLIPLoss`: computes `logits = (u @ v.T) * logit_scale.exp().clamp(max=100.0) + logit_bias`, targets `2 * eye(B) - 1`, loss `-F.logsigmoid(targets * logits).sum() / B`.
- `MatryoshkaBinarySigLIPLoss`: sums float SigLIP loss across each `d in matryoshka_dims` (re-normalizing each slice) + `binary_weight * siglip(F.normalize(STE(u_d)), F.normalize(STE(v_d)))`.
- `AnchorDistillationLoss`: `weight * (1.0 - F.cosine_similarity(z_student, z_teacher, dim=-1)).mean()`.
- `GradCacheStep`: Pass 1 runs encoders under `torch.no_grad()` in chunks of `chunk_size` to cache `u_all`, `v_all`; creates detached leaf copies with `requires_grad=True`, computes `loss_fn(u_leaf, v_leaf)` and `loss.backward()` to obtain `u_leaf.grad`, `v_leaf.grad` (and accumulate `loss_fn` parameter grads); Pass 2 re-runs each chunk with grad enabled and calls `torch.autograd.backward(u_chunk, u_grad_chunk)` and `torch.autograd.backward(v_chunk, v_grad_chunk)` (plus optional distillation loss on text chunks).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_losses_gradcache.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/omni_embed/losses.py src/omni_embed/gradcache.py tests/test_losses_gradcache.py
git commit -m "feat: implement MatryoshkaBinarySigLIPLoss, AnchorDistillationLoss, and GradCacheStep"
```

---

### Task 5: Streaming Dataset Registry, Resilient Decoder & Preflight Checker

**Files:**
- Create: `src/omni_embed/data.py`
- Create: `configs/datasets.yaml`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `processing_omni_embed.py` (`OmniEmbedProcessor`), `datasets` (`load_dataset`), `pyyaml`
- Produces:
  - `DatasetSpec` dataclass (`name`, `hf_id`, `subset`, `split`, `modality`, `media_col`, `text_col`, `weight`, `streaming=True`)
  - `load_dataset_registry(yaml_path: str | Path) -> dict[str, list[DatasetSpec]]`
  - `ResilientModalityStream(iterable, decode_fn, max_consecutive_errors: int = 32)` (tracks `skipped_count`)
  - `RoundRobinModalityBatcher(modality_iterators: dict[str, Iterator], weights: dict[str, float], batch_sizes: dict[str, int])` yielding `(modality, batch_items)`
  - `check_datasets(yaml_path: str | Path, num_probe_samples: int = 5) -> dict[str, dict]` + CLI `omni-embed-check-data`

- [ ] **Step 1: Write the failing data pipeline tests**

Create `tests/test_data.py`:
```python
import pytest

from omni_embed.data import (
    ResilientModalityStream,
    RoundRobinModalityBatcher,
    load_dataset_registry,
)


def test_resilient_stream_skips_corrupted_samples_and_tracks_count():
    raw = [{"id": 0}, {"id": "bad"}, {"id": 2}, {"id": "bad"}, {"id": 4}]

    def decode(item):
        if item["id"] == "bad":
            raise ValueError("corrupted media")
        return item["id"] * 10

    stream = ResilientModalityStream(raw, decode_fn=decode, max_consecutive_errors=3)
    out = list(stream)
    assert out == [0, 20, 40]
    assert stream.skipped_count == 2


def test_resilient_stream_raises_if_all_samples_fail():
    raw = [{"id": "bad"} for _ in range(5)]
    stream = ResilientModalityStream(raw, decode_fn=lambda _: (_ for _ in ()).throw(OSError("fail")), max_consecutive_errors=3)
    with pytest.raises(RuntimeError, match="consecutive"):
        list(stream)


def test_round_robin_batcher_yields_modality_homogeneous_batches():
    iters = {
        "image": iter([f"img_{i}" for i in range(10)]),
        "audio": iter([f"aud_{i}" for i in range(10)]),
    }
    batcher = RoundRobinModalityBatcher(
        modality_iterators=iters,
        weights={"image": 0.5, "audio": 0.5},
        batch_sizes={"image": 2, "audio": 3},
        seed=42,
    )
    batches = [next(batcher) for _ in range(4)]
    for mod, items in batches:
        assert mod in ("image", "audio")
        assert len(items) == (2 if mod == "image" else 3)
        assert all(x.startswith("img_" if mod == "image" else "aud_") for x in items)


def test_default_datasets_yaml_loads_all_four_modalities():
    reg = load_dataset_registry("configs/datasets.yaml")
    assert set(reg["train"].keys()) == {"image", "video", "audio", "text"}
    assert set(reg["eval"].keys()) == {"image", "video", "audio"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_data.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Create `configs/datasets.yaml` and implement `src/omni_embed/data.py`**

- `configs/datasets.yaml`: defines streamable Parquet/WebDataset candidates for `train` (`image`: `lmms-lab/COCO-Caption2017`, `pixparse/cc3m-wds`; `video`: `friedrichor/MSR-VTT`, `ShareGPT4Video`/fallback; `audio`: `OpenSound/AudioCaps`, `CLAPv2/Clotho`, `cvssp/WavCaps`; `text`: `sentence-transformers/all-nli`) and `eval` (`image`: `lmms-lab/flickr30k`; `video`: `friedrichor/MSR-VTT`; `audio`: `OpenSound/AudioCaps`, `CLAPv2/Clotho`), plus modality sampling weights (`video: 0.30, audio: 0.30, image: 0.25, text: 0.15`).
- `src/omni_embed/data.py`: implements `DatasetSpec`, `load_dataset_registry`, `ResilientModalityStream`, `RoundRobinModalityBatcher`, `build_streaming_dataloader`, and `check_datasets` / `main()` for `omni-embed-check-data`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_data.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add configs/datasets.yaml src/omni_embed/data.py tests/test_data.py
git commit -m "feat: add pluggable streaming dataset registry, resilient decoder, and preflight checker"
```

---

### Task 6: Two-Stage Trainer with LoRA, Atomic Checkpointing & YAML Configs

**Files:**
- Create: `src/omni_embed/trainer.py`
- Create: `configs/smoke_cpu.yaml`
- Create: `configs/stage1_a100_40gb.yaml`
- Create: `configs/stage1_a100_80gb.yaml`
- Create: `configs/stage2_qat_a100.yaml`
- Test: `tests/test_trainer.py`

**Interfaces:**
- Consumes: `modeling_omni_embed.py`, `losses.py`, `gradcache.py`, `data.py`
- Produces:
  - `TrainConfig` dataclass (stage `1|2`, `max_steps`, `lr`, `warmup_steps`, `weight_decay`, `precision="bf16"|"fp32"`, `chunk_size`, `virtual_batch_size`, `binary_weight`, `ste_beta_start`, `ste_beta_end`, `distill_weight`, `lora_r`, `lora_alpha`, `checkpoint_dir`, `save_every_steps`, `hf_checkpoint_repo`)
  - `OmniEmbedTrainer(model, config, batcher, anchor_teacher=None)` with `train() -> dict`, `save_checkpoint(step: int) -> Path` (atomic write via temp dir + rename), `load_latest_checkpoint() -> int`
  - CLI `omni-embed-train --config <yaml>`

- [ ] **Step 1: Write the failing trainer & checkpoint-resume tests**

Create `tests/test_trainer.py`:
```python
from pathlib import Path
import torch

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.modeling_omni_embed import OmniEmbedModel
from omni_embed.trainer import OmniEmbedTrainer, TrainConfig


def _synthetic_batcher(num_steps: int = 20):
    modalities = ["text", "image", "video", "audio"]
    for step in range(num_steps):
        mod = modalities[step % len(modalities)]
        txt = {"input_ids": torch.randint(0, 100, (8, 12))}
        if mod == "text":
            media = {"input_ids": torch.randint(0, 100, (8, 12))}
        elif mod == "image":
            media = {"pixel_values": torch.randn(8, 3, 32, 32)}
        elif mod == "video":
            media = {"video_pixel_values": torch.randn(8, 4, 3, 32, 32)}
        else:
            media = {"input_features": torch.randn(8, 1, 64, 64)}
        yield mod, media, txt


def _tiny_model() -> OmniEmbedModel:
    return OmniEmbedModel(
        OmniEmbedConfig(
            backbone_dim=64,
            embed_dim=1024,
            temporal_layers=1,
            temporal_heads=4,
            init_from_pretrained=False,
            use_tiny_test_backbones=True,
        )
    )


def test_stage1_train_and_atomic_checkpoint_resume(tmp_path: Path):
    cfg = TrainConfig(
        stage=1,
        max_steps=4,
        lr=1e-3,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        checkpoint_dir=str(tmp_path / "ckpt"),
        save_every_steps=2,
    )
    model = _tiny_model()
    trainer = OmniEmbedTrainer(model=model, config=cfg, batcher=_synthetic_batcher(10))
    metrics = trainer.train()
    assert metrics["global_step"] == 4
    assert (tmp_path / "ckpt" / "step_00000004" / "trainer_state.pt").exists()

    # Resume to step 6
    cfg.max_steps = 6
    resumed_model = _tiny_model()
    resumed = OmniEmbedTrainer(model=resumed_model, config=cfg, batcher=_synthetic_batcher(10))
    start_step = resumed.load_latest_checkpoint()
    assert start_step == 4
    metrics2 = resumed.train()
    assert metrics2["global_step"] == 6


def test_stage2_lora_qat_and_anchor_distillation(tmp_path: Path):
    cfg = TrainConfig(
        stage=2,
        max_steps=4,
        lr=5e-4,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        binary_weight=0.5,
        ste_beta_start=1.0,
        ste_beta_end=10.0,
        distill_weight=0.2,
        lora_r=4,
        lora_alpha=8,
        checkpoint_dir=str(tmp_path / "ckpt_s2"),
        save_every_steps=4,
    )
    model = _tiny_model()
    trainer = OmniEmbedTrainer(model=model, config=cfg, batcher=_synthetic_batcher(10))
    metrics = trainer.train()
    assert metrics["global_step"] == 4
    assert metrics["final_loss"] > 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_trainer.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/omni_embed/trainer.py` and YAML presets in `configs/`**

- `OmniEmbedTrainer`:
  - Stage 1 calls `model.freeze_anchor()`.
  - Stage 2 snapshots a frozen copy of `text_encoder` + `text_proj` as anchor teacher when `distill_weight > 0`, calls `model.apply_stage2_lora(...)`, linearly anneals `ste_beta` from `ste_beta_start` to `ste_beta_end` over the first half of Stage 2 before switching to hard STE (`beta=None`).
  - Uses `GradCacheStep`, cosine LR schedule with warmup, gradient clipping (`max_norm=1.0`), `torch.amp.autocast(dtype=torch.bfloat16)` on CUDA when `precision="bf16"`.
  - Atomic checkpointing: writes to `step_XXXXXXXX.tmp` and renames to `step_XXXXXXXX`, optionally syncing to `hf_checkpoint_repo` via `HfApi.upload_folder`.
- Create `configs/smoke_cpu.yaml`, `configs/stage1_a100_40gb.yaml` (chunk 64, virtual batch 1024), `configs/stage1_a100_80gb.yaml` (chunk 128, virtual batch 2048), `configs/stage2_qat_a100.yaml` (LoRA r=16, `binary_weight=0.5`, `distill_weight=0.2`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_trainer.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/omni_embed/trainer.py configs/*.yaml tests/test_trainer.py
git commit -m "feat: add two-stage OmniEmbedTrainer with LoRA, Binary QAT, atomic checkpoints, and A100 configs"
```

---

### Task 7: Evaluation Suite, Int8 Calibration & Release Gates

**Files:**
- Create: `src/omni_embed/evaluation.py`
- Test: `tests/test_evaluation.py`

**Interfaces:**
- Consumes: `quantization.py`, `modeling_omni_embed.py`
- Produces:
  - `compute_retrieval_metrics(sim_matrix: np.ndarray, ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]` (`R@1`, `R@5`, `R@10`, `MRR`)
  - `binary_rescore_retrieval(q_bits, c_bits, q_float, c_float, top_k_candidates: int = 100) -> dict[str, float]`
  - `evaluate_matryoshka_matrix(queries_f32: np.ndarray, corpus_f32: np.ndarray, int8_ranges: np.ndarray, dims=(1024, 512, 256, 128)) -> dict[str, dict[str, float]]`
  - `check_release_gates(report: dict, base_image_text_r1: float, force_publish: bool = False) -> tuple[bool, list[str]]`
  - `calibrate_model_int8(model: OmniEmbedModel, embeddings_sample: np.ndarray) -> np.ndarray` (stores `int8_ranges` on `model.config`)
  - CLI `omni-embed-eval`

- [ ] **Step 1: Write the failing evaluation & release-gate tests**

Create `tests/test_evaluation.py`:
```python
import numpy as np

from omni_embed.evaluation import (
    check_release_gates,
    compute_retrieval_metrics,
    evaluate_matryoshka_matrix,
)
from omni_embed.quantization import fit_int8_ranges


def test_retrieval_metrics_perfect_diagonal():
    sim = np.eye(20, dtype=np.float32)
    m = compute_retrieval_metrics(sim)
    assert m["R@1"] == 1.0 and m["R@5"] == 1.0 and m["MRR"] == 1.0


def test_evaluate_matryoshka_matrix_covers_all_dims_and_precisions():
    rng = np.random.default_rng(123)
    q = rng.standard_normal((32, 1024)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    c = q + 0.05 * rng.standard_normal((32, 1024)).astype(np.float32)
    c /= np.linalg.norm(c, axis=-1, keepdims=True)
    ranges = fit_int8_ranges(np.vstack([q, c]))
    matrix = evaluate_matryoshka_matrix(q, c, int8_ranges=ranges)
    assert "1024_float32" in matrix and "1024_binary" in matrix
    assert "1024_binary_rescore" in matrix and "128_int8" in matrix
    assert matrix["1024_binary_rescore"]["R@5"] >= matrix["1024_binary"]["R@5"]


def test_release_gates_fail_on_anchor_drift_and_allow_force_override():
    report = {
        "image_text": {
            "1024_float32": {"R@1": 0.70, "R@5": 0.90},
            "1024_binary": {"R@5": 0.80},
            "1024_binary_rescore": {"R@5": 0.88},
            "256_float32": {"R@5": 0.85},
        },
        "has_nan": False,
        "roundtrip_ok": True,
    }
    passed, reasons = check_release_gates(report, base_image_text_r1=0.75, force_publish=False)
    assert not passed and any("anchor drift" in r.lower() for r in reasons)
    passed_forced, _ = check_release_gates(report, base_image_text_r1=0.75, force_publish=True)
    assert passed_forced
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_evaluation.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/omni_embed/evaluation.py`**

Implement `compute_retrieval_metrics`, `binary_rescore_retrieval`, `evaluate_matryoshka_matrix` (covering all 4 Matryoshka dims × `{float32, int8, binary}` + `1024_binary_rescore`), `calibrate_model_int8`, `benchmark_throughput_and_footprint`, `check_release_gates` (enforcing the exact spec thresholds: ≤ 3.0 pp anchor R@1 drift, ≥ 85% binary-1024 R@5 retention, ≥ 95% binary→float32 rescore retention, ≥ 90% float32-256 R@5 retention, zero NaNs, passing roundtrip), and `omni-embed-eval` CLI.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_evaluation.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/omni_embed/evaluation.py tests/test_evaluation.py
git commit -m "feat: add cross-modal Matryoshka/binary evaluation suite, int8 calibration, and release gates"
```

---

### Task 8: ONNX Export, Sentence-Transformers Wrapper, HF Hub Packager & Colab Ultra Notebooks

**Files:**
- Create: `src/omni_embed/st_omni_embed.py`
- Create: `src/omni_embed/export_and_publish.py`
- Create: `notebooks/01_train_stage1.ipynb`
- Create: `notebooks/02_train_stage2_qat.ipynb`
- Create: `notebooks/03_evaluate_and_publish.ipynb`
- Test: `tests/test_export_and_publish.py`

**Interfaces:**
- Consumes: `configuration_omni_embed.py`, `modeling_omni_embed.py`, `processing_omni_embed.py`, `evaluation.py`, `onnx`, `onnxruntime`, `huggingface_hub`
- Produces:
  - `export_onnx_encoders(model: OmniEmbedModel, output_dir: Path, verify_parity: bool = True) -> dict[str, Path]` (exports `text_encoder.onnx`, `image_encoder.onnx`, `video_encoder.onnx`, `audio_encoder.onnx` and asserts max abs diff `< 1e-4` against PyTorch)
  - `render_model_card(repo_id: str, benchmark_report: dict, dataset_revisions: dict) -> str`
  - `package_for_hub(model: OmniEmbedModel, output_dir: Path, benchmark_report: dict, dataset_revisions: dict, export_onnx: bool = True) -> Path` (copies `configuration_omni_embed.py`, `modeling_omni_embed.py`, `processing_omni_embed.py`, `quantization.py`, `st_omni_embed.py`, writes `modules.json` + `README.md` + `model.safetensors` + `onnx/`)
  - `publish_to_hub(package_dir: Path, repo_id: str = "kunal0011/omni-embed-v1", private: bool = True)` + CLI `omni-embed-publish`

- [ ] **Step 1: Write the failing export & HF packaging tests**

Create `tests/test_export_and_publish.py`:
```python
import json
from pathlib import Path

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.export_and_publish import export_onnx_encoders, package_for_hub
from omni_embed.modeling_omni_embed import OmniEmbedModel


def _tiny_model() -> OmniEmbedModel:
    cfg = OmniEmbedConfig(
        backbone_dim=64,
        embed_dim=1024,
        temporal_layers=1,
        temporal_heads=4,
        default_video_frames=4,
        int8_ranges=[[-0.2] * 1024, [0.2] * 1024],
        init_from_pretrained=False,
        use_tiny_test_backbones=True,
    )
    return OmniEmbedModel(cfg).eval()


def test_export_onnx_all_four_encoders_with_ort_parity(tmp_path: Path):
    model = _tiny_model()
    paths = export_onnx_encoders(model, tmp_path / "onnx", verify_parity=True)
    assert set(paths.keys()) == {"text", "image", "video", "audio"}
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0


def test_package_for_hub_contains_required_files_and_model_card(tmp_path: Path):
    model = _tiny_model()
    pkg = package_for_hub(
        model=model,
        output_dir=tmp_path / "hub_pkg",
        benchmark_report={"image_text": {"1024_float32": {"R@1": 0.81, "R@5": 0.95}}},
        dataset_revisions={"image": "lmms-lab/COCO-Caption2017@main"},
        repo_id="kunal0011/omni-embed-v1",
        export_onnx=True,
    )
    for fname in (
        "config.json",
        "model.safetensors",
        "configuration_omni_embed.py",
        "modeling_omni_embed.py",
        "processing_omni_embed.py",
        "quantization.py",
        "st_omni_embed.py",
        "modules.json",
        "README.md",
    ):
        assert (pkg / fname).exists(), f"Missing {fname}"
    modules = json.loads((pkg / "modules.json").read_text())
    assert len(modules) >= 1 and "st_omni_embed" in modules[0]["type"]
    readme = (pkg / "README.md").read_text()
    assert "kunal0011/omni-embed-v1" in readme and "apache-2.0" in readme
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_export_and_publish.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `st_omni_embed.py`, `export_and_publish.py`, and Colab Ultra notebooks**

- `src/omni_embed/st_omni_embed.py`: `SentenceTransformer` v5.4+ compatible custom module delegating `tokenize`/`forward` to `OmniEmbedModel` + `OmniEmbedProcessor`.
- `src/omni_embed/export_and_publish.py`: ONNX export for all 4 modality encoders (opset 17, dynamic batch axis) with `onnxruntime.InferenceSession` numerical parity check (`atol=1e-4`), `render_model_card`, `package_for_hub`, `publish_to_hub` (`HfApi().upload_folder`), and `omni-embed-publish` CLI.
- Create valid `.ipynb` notebooks in `notebooks/`:
  - `01_train_stage1.ipynb`: Checks A100 VRAM (auto-selects 40GB vs 80GB YAML), mounts Google Drive, reads `HF_TOKEN` from `google.colab.userdata`, clones `kunal0011/omni-embed`, runs `omni-embed-check-data`, launches Stage 1 training with Drive/HF checkpointing.
  - `02_train_stage2_qat.ipynb`: Resumes from Stage 1 checkpoint, runs Stage 2 LoRA + Binary QAT + anchor distillation, merges LoRA weights, saves merged checkpoint.
  - `03_evaluate_and_publish.ipynb`: Runs `int8` calibration, executes full Matryoshka × precision evaluation suite, prints release gate verdict, exports ONNX, packages Hub directory, and pushes to `kunal0011/omni-embed-v1`.

- [ ] **Step 4: Run full test suite & verify everything passes**

Run: `.venv/bin/pytest tests/ -v`
Expected: All tests across all 8 tasks PASS on CPU.

- [ ] **Step 5: Commit & Push**

```bash
git add src/omni_embed/st_omni_embed.py src/omni_embed/export_and_publish.py notebooks/ tests/test_export_and_publish.py
git commit -m "feat: add ONNX export, sentence-transformers wrapper, HF Hub packager, and Colab Ultra notebooks"
git push origin main
```
