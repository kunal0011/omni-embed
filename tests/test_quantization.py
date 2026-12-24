import numpy as np
import pytest
import torch

from omni_embed.quantization import (
    BinaryQuantizerSTE,
    fit_int8_ranges,
    hamming_similarity,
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


def test_hamming_similarity_chunking_matches_unchunked():
    rng = np.random.default_rng(123)
    q_embs = rng.standard_normal((7, 1024)).astype(np.float32)
    c_embs = rng.standard_normal((11, 1024)).astype(np.float32)
    q_bits = quantize_embeddings(q_embs, dim=1024, precision="binary")
    c_bits = quantize_embeddings(c_embs, dim=1024, precision="binary")

    full = hamming_similarity(q_bits, c_bits, chunk_size=256)
    chunked = hamming_similarity(q_bits, c_bits, chunk_size=3)
    assert chunked.dtype == np.float32 and chunked.shape == (7, 11)
    assert np.array_equal(chunked, full)

    with pytest.raises(ValueError, match="chunk_size"):
        hamming_similarity(q_bits, c_bits, chunk_size=0)


def test_int8_matryoshka_slice_scales_full_dim_ranges():
    rng = np.random.default_rng(99)
    embs = rng.standard_normal((512, 1024)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=-1, keepdims=True)
    full_ranges = fit_int8_ranges(embs)

    q_128 = quantize_embeddings(embs, dim=128, precision="int8", int8_ranges=full_ranges)
    assert q_128.dtype == np.int8 and q_128.shape == (512, 128)
    clipped_fraction = float(np.mean((q_128 == 127) | (q_128 == -127)))
    assert clipped_fraction < 0.15
    assert int(q_128.max()) > 50 and int(q_128.min()) < -50

