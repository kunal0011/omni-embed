"""Matryoshka truncation and float32 / int8 / binary quantization utilities."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

MATRYOSHKA_DIMS: tuple[int, ...] = (128, 256, 512, 1024)
SUPPORTED_PRECISIONS: tuple[str, ...] = ("float32", "int8", "binary", "ubinary")

_MIN_INT8_SPAN = 1e-6
_POPCOUNT_LUT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def _validate_dim(dim: int, allowed_dims: tuple[int, ...]) -> None:
    if dim not in allowed_dims:
        allowed_str = ", ".join(str(d) for d in allowed_dims)
        raise ValueError(f"Unsupported Matryoshka dim {dim}; expected one of: {allowed_str}.")


def _validate_precision(precision: str) -> None:
    if precision not in SUPPORTED_PRECISIONS:
        supported_str = ", ".join(SUPPORTED_PRECISIONS)
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of: {supported_str}."
        )


def truncate_and_normalize(
    embeddings: torch.Tensor,
    dim: int,
    allowed_dims: tuple[int, ...] = MATRYOSHKA_DIMS,
) -> torch.Tensor:
    """Truncate embeddings to a Matryoshka dimension and L2-normalize along the last axis."""
    _validate_dim(dim, allowed_dims)
    if embeddings.shape[-1] < dim:
        raise ValueError(
            f"Cannot truncate embeddings of dimension {embeddings.shape[-1]} to {dim}."
        )
    return F.normalize(embeddings[..., :dim], p=2, dim=-1)


class BinaryQuantizerSTE(torch.autograd.Function):
    """Straight-through estimator for binary quantization.

    Uses hard sign (mapping exact 0 to +1) when ``beta is None``, or soft
    ``tanh(beta * x)`` during annealed quantization-aware training.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, beta: float | None = None) -> torch.Tensor:
        if beta is None:
            return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
        return torch.tanh(beta * x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output, None


def pack_binary(embeddings: np.ndarray) -> np.ndarray:
    """Pack float embeddings into uint8 bit-vectors (1 bit per dim, >0 -> 1)."""
    arr = np.asarray(embeddings)
    if arr.shape[-1] % 8 != 0:
        raise ValueError(
            f"Binary packing requires embedding dim divisible by 8, got {arr.shape[-1]}."
        )
    return np.packbits((arr > 0).astype(np.uint8), axis=-1)


def hamming_similarity(
    query_bits: np.ndarray,
    corpus_bits: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute pairwise Hamming similarity in [-1, 1] between packed uint8 arrays."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    q = np.asarray(query_bits, dtype=np.uint8)
    c = np.asarray(corpus_bits, dtype=np.uint8)
    if q.ndim != 2 or c.ndim != 2:
        raise ValueError(
            f"Expected 2D packed bit arrays, got shapes {q.shape} and {c.shape}."
        )
    if q.shape[1] != c.shape[1]:
        raise ValueError(
            f"Mismatched packed bit widths: {q.shape[1]} bytes vs {c.shape[1]} bytes."
        )
    if q.shape[1] == 0:
        raise ValueError("Cannot compute Hamming similarity on empty bit vectors.")

    n_bits = float(q.shape[1] * 8)
    out = np.empty((q.shape[0], c.shape[0]), dtype=np.float32)
    for i in range(0, q.shape[0], chunk_size):
        q_chunk = q[i : i + chunk_size]
        i_end = i + q_chunk.shape[0]
        for j in range(0, c.shape[0], chunk_size):
            c_chunk = c[j : j + chunk_size]
            j_end = j + c_chunk.shape[0]
            xor = np.bitwise_xor(q_chunk[:, None, :], c_chunk[None, :, :])
            hamming = _POPCOUNT_LUT[xor].sum(axis=-1, dtype=np.float32)
            out[i:i_end, j:j_end] = 1.0 - 2.0 * hamming / n_bits
    return out


def fit_int8_ranges(
    embeddings: np.ndarray,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
) -> np.ndarray:
    """Fit per-dimension percentile clipping bounds for affine int8 quantization.

    Returns a float32 array of shape ``[2, D]`` containing ``[low, high]`` bounds.
    """
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim < 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty >=2D embeddings, got shape {arr.shape}.")
    flat = arr.reshape(-1, arr.shape[-1])
    low, high = np.percentile(flat, [low_pct, high_pct], axis=0).astype(np.float32)
    too_narrow = (high - low) < _MIN_INT8_SPAN
    if np.any(too_narrow):
        high = np.where(too_narrow, low + _MIN_INT8_SPAN, high).astype(np.float32)
    return np.stack([low, high], axis=0).astype(np.float32)


def quantize_embeddings(
    embeddings: np.ndarray | torch.Tensor,
    dim: int = 1024,
    precision: str = "float32",
    int8_ranges: np.ndarray | None = None,
    allowed_dims: tuple[int, ...] = MATRYOSHKA_DIMS,
) -> np.ndarray:
    """Truncate, L2-normalize, and quantize embeddings to the requested precision."""
    _validate_dim(dim, allowed_dims)
    _validate_precision(precision)

    if isinstance(embeddings, torch.Tensor):
        tensor = embeddings.detach().to(dtype=torch.float32)
    else:
        tensor = torch.from_numpy(np.asarray(embeddings, dtype=np.float32))

    normalized = truncate_and_normalize(tensor, dim=dim, allowed_dims=allowed_dims)
    arr = normalized.cpu().numpy().astype(np.float32, copy=False)

    if precision == "float32":
        return arr

    if precision in ("binary", "ubinary"):
        return pack_binary(arr)

    if int8_ranges is None:
        raise RuntimeError(
            "precision='int8' requires calibrated int8_ranges; call fit_int8_ranges() first."
        )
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
    scaled = (arr - low) / span * 254.0 - 127.0
    return np.clip(np.rint(scaled), -127, 127).astype(np.int8)
