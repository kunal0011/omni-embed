"""Cross-modal Matryoshka/binary evaluation suite, int8 calibration, and release gates."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.data import (
    DatasetSpec,
    ResilientModalityStream,
    _collate_tensor_dicts,
    _decode_media_item,
    _open_hf_dataset,
    load_dataset_registry,
)
from omni_embed.modeling_omni_embed import OmniEmbedModel
from omni_embed.processing_omni_embed import OmniEmbedProcessor
from omni_embed.quantization import (
    MATRYOSHKA_DIMS,
    fit_int8_ranges,
    hamming_similarity,
    quantize_embeddings,
)

MAX_ANCHOR_DRIFT_R1 = 0.03
MIN_BINARY_1024_RETENTION = 0.85
MIN_BINARY_RESCORE_RETENTION = 0.95
MIN_MATRYOSHKA_256_RETENTION = 0.90
_BOUNDARY_EPS = 1e-9
_MIN_INT8_SPAN = 1e-6
_NORM_EPS = 1e-12


def _l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, _NORM_EPS)


def _dequantize_int8(
    quantized: np.ndarray,
    int8_ranges: np.ndarray,
    dim: int,
) -> np.ndarray:
    """Invert affine int8 quantization using calibrated per-dimension ranges."""
    ranges = np.asarray(int8_ranges, dtype=np.float32)
    if ranges.ndim != 2 or ranges.shape[0] != 2 or ranges.shape[1] < dim:
        raise ValueError(
            f"int8_ranges must have shape [2, D] with D >= {dim}, got {ranges.shape}."
        )
    full_dim = ranges.shape[1]
    low = ranges[0, :dim]
    high = ranges[1, :dim]
    if dim < full_dim:
        scale = math.sqrt(full_dim / dim)
        low = low * scale
        high = high * scale
    span = np.maximum(high - low, _MIN_INT8_SPAN)
    return (quantized.astype(np.float32) + 127.0) / 254.0 * span + low


def compute_retrieval_metrics(
    sim_matrix: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Compute Recall@K and MRR assuming query ``i`` matches corpus item ``i``.

    Uses conservative tie-breaking (all candidates with score >= positive count
    toward its 1-indexed rank) so discrete similarities cannot benefit from
    column ordering. Non-finite positive scores receive rank ``+inf``.
    """
    sim = np.asarray(sim_matrix, dtype=np.float64)
    if sim.ndim != 2 or sim.shape[0] == 0 or sim.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D similarity matrix, got shape {sim.shape}.")
    n_q, n_c = sim.shape
    if n_q > n_c:
        raise ValueError(
            f"Expected num_queries <= num_corpus for diagonal matching, got {sim.shape}."
        )
    if not ks or any(k <= 0 for k in ks):
        raise ValueError(f"ks must contain positive integers, got {ks}.")

    diag = np.diag(sim)
    finite_diag = np.isfinite(diag)
    counts = np.sum(sim >= diag[:, None], axis=1).astype(np.float64)
    ranks = np.where(finite_diag, counts, np.inf)

    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"R@{k}"] = float(np.mean(ranks <= k))
    metrics["MRR"] = float(np.mean(1.0 / ranks))
    return metrics


def binary_rescore_retrieval(
    q_bits: np.ndarray,
    c_bits: np.ndarray,
    q_float: np.ndarray,
    c_float: np.ndarray,
    top_k_candidates: int = 100,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Two-stage retrieval: Hamming top-K candidate selection + float32 cosine rescore."""
    if top_k_candidates <= 0:
        raise ValueError(f"top_k_candidates must be positive, got {top_k_candidates}.")

    q_b = np.asarray(q_bits, dtype=np.uint8)
    c_b = np.asarray(c_bits, dtype=np.uint8)
    q_f = _l2_normalize_np(q_float)
    c_f = _l2_normalize_np(c_float)

    if q_b.ndim != 2 or c_b.ndim != 2 or q_f.ndim != 2 or c_f.ndim != 2:
        raise ValueError("Expected 2D arrays for binary bits and float embeddings.")
    if q_b.shape[0] != q_f.shape[0] or c_b.shape[0] != c_f.shape[0]:
        raise ValueError(
            "Batch size mismatch between binary and float embeddings: "
            f"q=({q_b.shape[0]}, {q_f.shape[0]}), c=({c_b.shape[0]}, {c_f.shape[0]})."
        )
    if q_f.shape[1] != c_f.shape[1]:
        raise ValueError(
            f"Float embedding dim mismatch: {q_f.shape[1]} vs {c_f.shape[1]}."
        )

    hamming_sim = hamming_similarity(q_b, c_b)
    n_q, n_c = hamming_sim.shape
    k = min(int(top_k_candidates), n_c)

    rescored = np.full((n_q, n_c), -np.inf, dtype=np.float32)
    if k == n_c:
        rescored[:] = q_f @ c_f.T
    else:
        for i in range(n_q):
            top_idx = np.argpartition(-hamming_sim[i], k - 1)[:k]
            rescored[i, top_idx] = q_f[i] @ c_f[top_idx].T

    return compute_retrieval_metrics(rescored, ks=ks)


def evaluate_matryoshka_matrix(
    queries_f32: np.ndarray,
    corpus_f32: np.ndarray,
    int8_ranges: np.ndarray,
    dims: tuple[int, ...] = (1024, 512, 256, 128),
    top_k_candidates: int = 100,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, dict[str, float]]:
    """Evaluate retrieval metrics across Matryoshka dims and float32/int8/binary precisions."""
    q_arr = np.asarray(queries_f32, dtype=np.float32)
    c_arr = np.asarray(corpus_f32, dtype=np.float32)
    if q_arr.ndim != 2 or c_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D query/corpus arrays, got shapes {q_arr.shape} and {c_arr.shape}."
        )
    if q_arr.shape[1] != c_arr.shape[1]:
        raise ValueError(
            f"Query/corpus embedding dim mismatch: {q_arr.shape[1]} vs {c_arr.shape[1]}."
        )

    allowed_dims = tuple(dims)
    results: dict[str, dict[str, float]] = {}

    for dim in allowed_dims:
        q_f = quantize_embeddings(q_arr, dim=dim, precision="float32", allowed_dims=allowed_dims)
        c_f = quantize_embeddings(c_arr, dim=dim, precision="float32", allowed_dims=allowed_dims)
        results[f"{dim}_float32"] = compute_retrieval_metrics(q_f @ c_f.T, ks=ks)

        q_i8 = quantize_embeddings(
            q_arr,
            dim=dim,
            precision="int8",
            int8_ranges=int8_ranges,
            allowed_dims=allowed_dims,
        )
        c_i8 = quantize_embeddings(
            c_arr,
            dim=dim,
            precision="int8",
            int8_ranges=int8_ranges,
            allowed_dims=allowed_dims,
        )
        q_i8_norm = _l2_normalize_np(_dequantize_int8(q_i8, int8_ranges, dim))
        c_i8_norm = _l2_normalize_np(_dequantize_int8(c_i8, int8_ranges, dim))
        results[f"{dim}_int8"] = compute_retrieval_metrics(q_i8_norm @ c_i8_norm.T, ks=ks)

        q_b = quantize_embeddings(q_arr, dim=dim, precision="binary", allowed_dims=allowed_dims)
        c_b = quantize_embeddings(c_arr, dim=dim, precision="binary", allowed_dims=allowed_dims)
        results[f"{dim}_binary"] = compute_retrieval_metrics(hamming_similarity(q_b, c_b), ks=ks)

        if dim == 1024:
            results["1024_binary_rescore"] = binary_rescore_retrieval(
                q_b,
                c_b,
                q_f,
                c_f,
                top_k_candidates=top_k_candidates,
                ks=ks,
            )

    return results


def calibrate_model_int8(
    model: OmniEmbedModel,
    embeddings_sample: np.ndarray,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
) -> np.ndarray:
    """Fit per-dimension int8 clipping ranges and store them on ``model.config``."""
    arr = np.asarray(embeddings_sample, dtype=np.float32)
    if arr.ndim < 2 or arr.shape[-1] != model.config.embed_dim:
        raise ValueError(
            f"Expected calibration embeddings ending in dim {model.config.embed_dim}, "
            f"got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Calibration embeddings must be finite (no NaN or Inf values).")
    arr_norm = _l2_normalize_np(arr)
    ranges = fit_int8_ranges(arr_norm, low_pct=low_pct, high_pct=high_pct)
    model.config.int8_ranges = ranges.tolist()
    return ranges


def _batch_size_for_inputs(inputs: dict[str, torch.Tensor]) -> int:
    for tensor in inputs.values():
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1:
            return int(tensor.shape[0])
    return 1


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_throughput_and_footprint(
    model: OmniEmbedModel,
    sample_inputs: dict[str, dict[str, torch.Tensor]],
    num_iters: int = 10,
    warmup_iters: int = 2,
    dim: int = 1024,
) -> dict[str, Any]:
    """Measure per-modality latency/throughput and verify bytes-per-vector footprint."""
    if num_iters <= 0:
        raise ValueError(f"num_iters must be positive, got {num_iters}.")
    if warmup_iters < 0:
        raise ValueError(f"warmup_iters must be non-negative, got {warmup_iters}.")

    model.eval()
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    modalities_stats: dict[str, dict[str, Any]] = {}
    has_nan = False

    for modality, raw_inputs in sample_inputs.items():
        inputs = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in raw_inputs.items()
        }
        batch_size = _batch_size_for_inputs(inputs)

        with torch.no_grad():
            for _ in range(warmup_iters):
                out = model.encode(modality, inputs, dim=dim, precision="float32")
                if not np.all(np.isfinite(out)):
                    has_nan = True

            _sync_if_cuda(device)
            t0 = time.perf_counter()
            for _ in range(num_iters):
                out = model.encode(modality, inputs, dim=dim, precision="float32")
                if not np.all(np.isfinite(out)):
                    has_nan = True
            _sync_if_cuda(device)
            elapsed = max(time.perf_counter() - t0, 1e-12)

        total_items = batch_size * num_iters
        modalities_stats[modality] = {
            "batch_size": batch_size,
            "num_iters": num_iters,
            "elapsed_sec": float(elapsed),
            "ms_per_item": float((elapsed * 1000.0) / total_items),
            "items_per_sec": float(total_items / elapsed),
        }

    embed_dim = int(model.config.embed_dim)
    allowed_dims = tuple(model.config.matryoshka_dims or MATRYOSHKA_DIMS)
    probe = np.zeros((1, embed_dim), dtype=np.float32)
    int8_ranges = (
        None
        if model.config.int8_ranges is None
        else np.asarray(model.config.int8_ranges, dtype=np.float32)
    )

    bytes_per_vector: dict[str, int] = {}
    for d in sorted(allowed_dims, reverse=True):
        f32_vec = quantize_embeddings(probe, dim=d, precision="float32", allowed_dims=allowed_dims)
        bin_vec = quantize_embeddings(probe, dim=d, precision="binary", allowed_dims=allowed_dims)
        bytes_per_vector[f"{d}_float32"] = int(f32_vec.nbytes)
        bytes_per_vector[f"{d}_binary"] = int(bin_vec.nbytes)
        if int8_ranges is not None:
            i8_vec = quantize_embeddings(
                probe,
                dim=d,
                precision="int8",
                int8_ranges=int8_ranges,
                allowed_dims=allowed_dims,
            )
            bytes_per_vector[f"{d}_int8"] = int(i8_vec.nbytes)
        else:
            bytes_per_vector[f"{d}_int8"] = int(d)

    return {
        "device": str(device),
        "dim": dim,
        "modalities": modalities_stats,
        "bytes_per_vector": bytes_per_vector,
        "has_nan": has_nan,
    }


def check_release_gates(
    report: dict[str, Any],
    base_image_text_r1: float,
    force_publish: bool = False,
) -> tuple[bool, list[str]]:
    """Validate evaluation report against the OmniEmbed release-gate thresholds."""
    reasons: list[str] = []
    image_text = report.get("image_text") or {}
    f32_1024 = image_text.get("1024_float32") or {}

    r1 = f32_1024.get("R@1")
    r1_valid = r1 is not None and np.isfinite(r1)
    base_r1_valid = (
        base_image_text_r1 is not None
        and np.isfinite(base_image_text_r1)
        and 0.0 <= float(base_image_text_r1) <= 1.0
    )
    if not r1_valid:
        reasons.append("Missing or non-finite image_text 1024_float32 R@1 metric.")
    if not base_r1_valid:
        reasons.append(
            f"Missing, non-finite, or out-of-range base_image_text_r1 ({base_image_text_r1!r}); "
            "expected a finite value in [0.0, 1.0]."
        )
    if r1_valid and base_r1_valid:
        drift = float(base_image_text_r1) - float(r1)
        if drift > MAX_ANCHOR_DRIFT_R1 + _BOUNDARY_EPS:
            reasons.append(
                f"Image-text anchor drift {drift:.4f} exceeds max allowed "
                f"{MAX_ANCHOR_DRIFT_R1:.4f} (R@1 {r1:.4f} vs base {base_image_text_r1:.4f})."
            )

    r5 = f32_1024.get("R@5")
    if r5 is None or not np.isfinite(r5) or float(r5) <= 0.0:
        reasons.append("Missing or non-positive image_text 1024_float32 R@5 baseline.")
    else:
        baseline_r5 = float(r5)
        retention_checks = (
            ("1024_binary", MIN_BINARY_1024_RETENTION),
            ("1024_binary_rescore", MIN_BINARY_RESCORE_RETENTION),
            ("256_float32", MIN_MATRYOSHKA_256_RETENTION),
        )
        for key, min_ratio in retention_checks:
            candidate_r5 = (image_text.get(key) or {}).get("R@5")
            if candidate_r5 is None or not np.isfinite(candidate_r5):
                reasons.append(f"Missing or non-finite image_text {key} R@5 metric.")
            else:
                required = min_ratio * baseline_r5
                if float(candidate_r5) < required - _BOUNDARY_EPS:
                    reasons.append(
                        f"image_text {key} R@5 retention below {min_ratio:.0%}: "
                        f"{candidate_r5:.4f} < {required:.4f} (1024_float32 R@5={baseline_r5:.4f})."
                    )

    if report.get("has_nan", False):
        reasons.append("NaN/Inf embeddings detected during evaluation.")

    if not report.get("roundtrip_ok", False):
        reasons.append("from_pretrained() roundtrip smoke test failed or was not run.")

    passed = len(reasons) == 0 or bool(force_publish)
    return passed, reasons


def _make_dummy_modality_inputs(
    model: OmniEmbedModel,
    batch_size: int = 2,
    device: torch.device | str = "cpu",
) -> dict[str, dict[str, torch.Tensor]]:
    if model.config.use_tiny_test_backbones:
        img_size = 16
        spec_size = 32
        num_mel_bins = 32
        vocab_size = 100
        seq_len = 8
    else:
        vision_cfg = getattr(model.config, "vision_config", None) or {}
        audio_cfg = getattr(model.config, "audio_config", None) or {}
        text_cfg = getattr(model.config, "text_config", None) or {}
        img_size = int(vision_cfg.get("image_size", 224))
        spec_size = int(audio_cfg.get("spec_size", 256))
        num_mel_bins = int(audio_cfg.get("num_mel_bins", 64))
        vocab_size = int(text_cfg.get("vocab_size", 32000))
        seq_len = min(8, int(text_cfg.get("max_position_embeddings", 8)))
    return {
        "text": {
            "input_ids": torch.randint(0, vocab_size, (batch_size, seq_len), device=device),
            "attention_mask": torch.ones((batch_size, seq_len), dtype=torch.long, device=device),
        },
        "image": {
            "pixel_values": torch.randn(batch_size, 3, img_size, img_size, device=device),
        },
        "video": {
            "video_pixel_values": torch.randn(batch_size, 2, 3, img_size, img_size, device=device),
        },
        "audio": {
            "input_features": torch.randn(batch_size, 1, spec_size, num_mel_bins, device=device),
        },
    }


def _check_all_modalities_finite(
    model: OmniEmbedModel,
    sample_inputs: dict[str, dict[str, torch.Tensor]],
) -> bool:
    model.eval()
    for modality, inputs in sample_inputs.items():
        out = model.encode(modality, inputs, dim=model.config.embed_dim, precision="float32")
        if not np.all(np.isfinite(out)):
            return False
    return True


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _run_smoke_test(top_k_candidates: int) -> dict[str, Any]:
    config = OmniEmbedConfig(
        backbone_dim=32,
        embed_dim=1024,
        temporal_layers=1,
        temporal_heads=4,
        use_tiny_test_backbones=True,
        init_from_pretrained=False,
    )
    model = OmniEmbedModel(config).eval()

    rng = np.random.default_rng(42)
    q = _l2_normalize_np(rng.standard_normal((32, 1024)).astype(np.float32))
    c = _l2_normalize_np(q + 0.05 * rng.standard_normal((32, 1024)).astype(np.float32))
    ranges = calibrate_model_int8(model, np.vstack([q, c]))

    matrix = evaluate_matryoshka_matrix(
        q,
        c,
        int8_ranges=ranges,
        top_k_candidates=top_k_candidates,
    )
    sample_inputs = _make_dummy_modality_inputs(model, batch_size=2, device="cpu")
    benchmark = benchmark_throughput_and_footprint(
        model,
        sample_inputs,
        num_iters=2,
        warmup_iters=1,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        model.save_pretrained(tmp_dir)
        reloaded = OmniEmbedModel.from_pretrained(tmp_dir).eval()
        roundtrip_ok = _check_all_modalities_finite(reloaded, sample_inputs)

    return {
        "mode": "smoke_test",
        "image_text": matrix,
        "benchmark": benchmark,
        "has_nan": bool(benchmark["has_nan"]),
        "roundtrip_ok": bool(roundtrip_ok),
    }


def _extract_spec_embeddings(
    model: OmniEmbedModel,
    processor: OmniEmbedProcessor,
    spec: DatasetSpec,
    *,
    max_samples: int,
    batch_size: int,
    device: torch.device,
    num_frames: int,
    base_siglip: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Stream up to ``max_samples`` pairs from ``spec`` and encode queries & corpus."""
    raw_ds = _open_hf_dataset(spec)

    def _decode(row: dict[str, Any]) -> tuple[dict[str, torch.Tensor], str]:
        return _decode_media_item(row, spec, processor, num_frames=num_frames)

    stream = ResilientModalityStream(raw_ds, decode_fn=_decode, max_consecutive_errors=32)

    q_chunks: list[np.ndarray] = []
    c_chunks: list[np.ndarray] = []
    base_q_chunks: list[np.ndarray] = []
    base_c_chunks: list[np.ndarray] = []

    media_buf: list[dict[str, torch.Tensor]] = []
    text_buf: list[str] = []
    collected = 0
    effective_bs = min(batch_size, 16) if spec.modality == "video" else batch_size
    amp_enabled = device.type == "cuda"

    def _flush() -> None:
        if not media_buf:
            return
        media_batch = {
            k: v.to(device, non_blocking=True)
            for k, v in _collate_tensor_dicts(media_buf).items()
        }
        text_batch = {
            k: v.to(device, non_blocking=True)
            for k, v in processor(text=text_buf, return_tensors="pt").items()
        }
        with torch.no_grad(), torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp_enabled,
        ):
            q_emb = model.encode_text(**text_batch).float().cpu().numpy()
            if spec.modality == "image":
                c_emb = model.encode_image(**media_batch).float().cpu().numpy()
            elif spec.modality == "video":
                c_emb = model.encode_video(**media_batch).float().cpu().numpy()
            elif spec.modality == "audio":
                c_emb = model.encode_audio(**media_batch).float().cpu().numpy()
            elif spec.modality == "text":
                c_emb = model.encode_text(**media_batch).float().cpu().numpy()
            else:
                raise ValueError(f"Unsupported eval modality: {spec.modality!r}")

            if base_siglip is not None and spec.modality == "image":
                bq = base_siglip.text_model(
                    input_ids=text_batch["input_ids"],
                    attention_mask=text_batch.get("attention_mask"),
                ).pooler_output.float().cpu().numpy()
                bc = base_siglip.vision_model(
                    pixel_values=media_batch["pixel_values"],
                ).pooler_output.float().cpu().numpy()
                base_q_chunks.append(_l2_normalize_np(bq))
                base_c_chunks.append(_l2_normalize_np(bc))

        q_chunks.append(q_emb)
        c_chunks.append(c_emb)
        media_buf.clear()
        text_buf.clear()

    for media_tensors, text in stream:
        media_buf.append(media_tensors)
        text_buf.append(text)
        collected += 1
        if len(media_buf) >= effective_bs:
            _flush()
        if collected >= max_samples:
            break
    _flush()

    if not q_chunks:
        raise RuntimeError(f"No eval samples decoded for {spec.name} ({spec.hf_id}).")

    q_all = np.concatenate(q_chunks, axis=0)
    c_all = np.concatenate(c_chunks, axis=0)

    base_r1: float | None = None
    if base_q_chunks and base_c_chunks:
        bq_all = np.concatenate(base_q_chunks, axis=0)
        bc_all = np.concatenate(base_c_chunks, axis=0)
        base_r1 = float(compute_retrieval_metrics(bq_all @ bc_all.T, ks=(1,))["R@1"])

    return q_all, c_all, base_r1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omni-embed-eval",
        description="Evaluate OmniEmbed Matryoshka/binary checkpoints and check release gates.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to a saved OmniEmbed checkpoint directory.",
    )
    parser.add_argument(
        "--embeddings-npz",
        type=Path,
        default=None,
        help="Optional .npz containing queries_f32, corpus_f32, and optional calibration_f32.",
    )
    parser.add_argument(
        "--datasets-config",
        type=Path,
        default=None,
        help="Optional datasets.yaml to stream & extract held-out eval embeddings automatically.",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=500,
        help="Maximum held-out samples to encode per eval dataset when using --datasets-config.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32,
        help="Batch size for held-out eval embedding extraction (video capped at 16).",
    )
    parser.add_argument(
        "--measure-base-siglip",
        action="store_true",
        help="Measure base SigLIP2 image-text R@1 on the exact same eval samples.",
    )
    parser.add_argument(
        "--save-embeddings-npz",
        type=Path,
        default=None,
        help="Optional path to save extracted image-text & multimodal calibration embeddings (.npz).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to write the evaluation report JSON.",
    )
    parser.add_argument(
        "--base-image-text-r1",
        type=float,
        default=None,
        help="Baseline SigLIP image-text 1024_float32 R@1 for anchor-drift release gating.",
    )
    parser.add_argument(
        "--calibrate-int8",
        action="store_true",
        help="Calibrate int8_ranges from the loaded embeddings and save to model config.json.",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=4096,
        help="Maximum number of samples used for int8 range calibration.",
    )
    parser.add_argument(
        "--top-k-candidates",
        type=int,
        default=100,
        help="Number of Hamming candidates passed to float32 rescoring.",
    )
    parser.add_argument(
        "--force-publish",
        action="store_true",
        help="Allow release gates to pass with warnings even if a threshold fails.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a synthetic CPU evaluation, roundtrip check, and throughput benchmark.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.smoke_test:
        report = _run_smoke_test(top_k_candidates=args.top_k_candidates)
        exit_code = 0
    else:
        if args.model_dir is None:
            parser.error("Provide either --smoke-test or --model-dir.")

        device = _resolve_device(args.device)
        model = OmniEmbedModel.from_pretrained(str(args.model_dir)).to(device).eval()
        sample_inputs = _make_dummy_modality_inputs(model, batch_size=2, device=device)
        roundtrip_ok = _check_all_modalities_finite(model, sample_inputs)
        benchmark = benchmark_throughput_and_footprint(
            model,
            sample_inputs,
            num_iters=5,
            warmup_iters=1,
        )

        report = {
            "mode": "checkpoint",
            "model_dir": str(args.model_dir),
            "benchmark": benchmark,
            "has_nan": bool(benchmark["has_nan"]),
            "roundtrip_ok": bool(roundtrip_ok),
        }

        if args.embeddings_npz is not None:
            with np.load(args.embeddings_npz) as data:
                q = np.asarray(data["queries_f32"], dtype=np.float32)
                c = np.asarray(data["corpus_f32"], dtype=np.float32)
                calib_pool = (
                    np.asarray(data["calibration_f32"], dtype=np.float32)
                    if "calibration_f32" in data
                    else np.vstack([q, c])
                )
            if args.calibration_samples > 0 and calib_pool.shape[0] > args.calibration_samples:
                calib_pool = calib_pool[: args.calibration_samples]

            npz_has_nan = not (
                np.all(np.isfinite(q))
                and np.all(np.isfinite(c))
                and np.all(np.isfinite(calib_pool))
            )
            report["has_nan"] = bool(report["has_nan"] or npz_has_nan)

            if args.calibrate_int8:
                ranges = calibrate_model_int8(model, calib_pool)
                model.config.save_pretrained(str(args.model_dir))
            elif model.config.int8_ranges is not None:
                ranges = np.asarray(model.config.int8_ranges, dtype=np.float32)
            else:
                ranges = fit_int8_ranges(calib_pool)

            report["image_text"] = evaluate_matryoshka_matrix(
                q,
                c,
                int8_ranges=ranges,
                top_k_candidates=args.top_k_candidates,
            )
        elif args.datasets_config is not None:
            if (args.model_dir / "omni_embed_processor_config.json").exists():
                processor = OmniEmbedProcessor.from_pretrained(str(args.model_dir))
            else:
                processor = OmniEmbedProcessor.from_pretrained(
                    model.config.vision_text_backbone,
                    audio_backbone=model.config.audio_backbone,
                )

            registry = load_dataset_registry(args.datasets_config)
            eval_specs_by_mod = registry.get("eval", {})

            base_siglip = None
            if args.measure_base_siglip and not model.config.use_tiny_test_backbones:
                from transformers import SiglipModel

                print(
                    f"[eval] loading base SigLIP2 backbone ({model.config.vision_text_backbone}) "
                    "for apples-to-apples R@1 baseline...",
                    flush=True,
                )
                base_siglip = (
                    SiglipModel.from_pretrained(model.config.vision_text_backbone)
                    .to(device)
                    .eval()
                )

            extracted: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            calib_chunks: list[np.ndarray] = []
            measured_base_r1: float | None = None

            for modality, specs in eval_specs_by_mod.items():
                enabled = [s for s in specs if s.enabled]
                for spec in enabled:
                    task_key = (
                        f"{modality}_text"
                        if len(enabled) == 1
                        else f"{modality}_text_{spec.name}"
                    )
                    print(
                        f"[eval] extracting up to {args.eval_samples} samples for "
                        f"{task_key} ({spec.hf_id})...",
                        flush=True,
                    )
                    q_arr, c_arr, spec_base_r1 = _extract_spec_embeddings(
                        model,
                        processor,
                        spec,
                        max_samples=args.eval_samples,
                        batch_size=args.eval_batch_size,
                        device=device,
                        num_frames=int(model.config.default_video_frames),
                        base_siglip=base_siglip if modality == "image" else None,
                    )
                    print(
                        f"[eval] {task_key}: encoded {q_arr.shape[0]} pairs",
                        flush=True,
                    )
                    extracted[task_key] = (q_arr, c_arr)
                    calib_chunks.extend([q_arr, c_arr])
                    if spec_base_r1 is not None and measured_base_r1 is None:
                        measured_base_r1 = spec_base_r1
                        report["base_image_text_r1"] = measured_base_r1
                        print(
                            f"[eval] measured base SigLIP2 image_text R@1 = {measured_base_r1:.4f}",
                            flush=True,
                        )
                    if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(c_arr))):
                        report["has_nan"] = True

            if base_siglip is not None:
                del base_siglip
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if calib_chunks:
                calib_pool = np.vstack(calib_chunks)
                if args.calibration_samples > 0 and calib_pool.shape[0] > args.calibration_samples:
                    rng = np.random.default_rng(42)
                    idx = rng.choice(calib_pool.shape[0], size=args.calibration_samples, replace=False)
                    calib_pool = calib_pool[idx]

                if args.save_embeddings_npz is not None and "image_text" in extracted:
                    args.save_embeddings_npz.parent.mkdir(parents=True, exist_ok=True)
                    img_q, img_c = extracted["image_text"]
                    np.savez(
                        args.save_embeddings_npz,
                        queries_f32=img_q,
                        corpus_f32=img_c,
                        calibration_f32=calib_pool,
                    )

                if args.calibrate_int8:
                    ranges = calibrate_model_int8(model, calib_pool)
                    model.config.save_pretrained(str(args.model_dir))
                elif model.config.int8_ranges is not None:
                    ranges = np.asarray(model.config.int8_ranges, dtype=np.float32)
                else:
                    ranges = fit_int8_ranges(calib_pool)

                for task_key, (q_arr, c_arr) in extracted.items():
                    report[task_key] = evaluate_matryoshka_matrix(
                        q_arr,
                        c_arr,
                        int8_ranges=ranges,
                        top_k_candidates=args.top_k_candidates,
                    )

            if measured_base_r1 is not None:
                args.base_image_text_r1 = measured_base_r1

        exit_code = 0
        if args.base_image_text_r1 is not None:
            passed, reasons = check_release_gates(
                report,
                base_image_text_r1=args.base_image_text_r1,
                force_publish=args.force_publish,
            )
            report["release_gates"] = {
                "passed": passed,
                "force_publish": bool(args.force_publish),
                "reasons": reasons,
            }
            if not passed:
                exit_code = 1

    payload = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
