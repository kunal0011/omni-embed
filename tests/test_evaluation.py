from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.evaluation import (
    benchmark_throughput_and_footprint,
    binary_rescore_retrieval,
    calibrate_model_int8,
    check_release_gates,
    compute_retrieval_metrics,
    evaluate_matryoshka_matrix,
    main,
)
from omni_embed.modeling_omni_embed import OmniEmbedModel
from omni_embed.quantization import fit_int8_ranges, pack_binary


def test_retrieval_metrics_perfect_diagonal():
    sim = np.eye(20, dtype=np.float32)
    m = compute_retrieval_metrics(sim)
    assert m["R@1"] == 1.0 and m["R@5"] == 1.0 and m["R@10"] == 1.0 and m["MRR"] == 1.0


def test_retrieval_metrics_handles_ties_and_non_square():
    # Row 0: positive at 0 is rank 1; Row 1: positive at 1 ties with 0 (rank 2);
    # Row 2: positive at 2 is rank 3.
    sim = np.array(
        [
            [0.9, 0.2, 0.1, 0.0],
            [0.8, 0.8, 0.1, 0.0],
            [0.9, 0.8, 0.7, 0.0],
        ],
        dtype=np.float32,
    )
    m = compute_retrieval_metrics(sim, ks=(1, 2, 5))
    assert m["R@1"] == pytest.approx(1.0 / 3.0)
    assert m["R@2"] == pytest.approx(2.0 / 3.0)
    assert m["R@5"] == pytest.approx(1.0)
    assert m["MRR"] == pytest.approx((1.0 + 0.5 + 1.0 / 3.0) / 3.0)


def test_retrieval_metrics_rejects_invalid_and_handles_nan():
    with pytest.raises(ValueError):
        compute_retrieval_metrics(np.zeros((2, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        compute_retrieval_metrics(np.zeros((4, 2), dtype=np.float32))

    sim = np.eye(3, dtype=np.float32)
    sim[1, 1] = np.nan
    m = compute_retrieval_metrics(sim, ks=(1, 5))
    assert m["R@1"] == pytest.approx(2.0 / 3.0)
    assert m["R@5"] == pytest.approx(2.0 / 3.0)
    assert m["MRR"] == pytest.approx(2.0 / 3.0)


def test_binary_rescore_excludes_candidates_outside_top_k():
    # Construct 5 orthogonal-ish items where query 0's true match (index 0) is worst in Hamming
    # similarity, so with top_k_candidates=2 it must NOT be retrieved even though float matches.
    q_bits = np.array([[0b00000000]], dtype=np.uint8)
    c_bits = np.array(
        [
            [0b11111111],  # Hamming sim = -1.0 (true positive, excluded from top-2)
            [0b00000000],  # Hamming sim = +1.0
            [0b00000001],  # Hamming sim = +0.75
            [0b00001111],  # Hamming sim =  0.0
            [0b01111111],  # Hamming sim = -0.75
        ],
        dtype=np.uint8,
    )
    q_float = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    c_float = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # Exact float match, but outside Hamming top-2
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    miss = binary_rescore_retrieval(q_bits, c_bits, q_float, c_float, top_k_candidates=2)
    assert miss["R@1"] == 0.0
    assert miss["R@5"] == 0.0
    assert miss["R@10"] == 0.0
    assert miss["MRR"] == 0.0

    hit = binary_rescore_retrieval(q_bits, c_bits, q_float, c_float, top_k_candidates=5)
    assert hit["R@1"] == 1.0
    assert hit["MRR"] == 1.0


def test_binary_rescore_matches_float_cosine_when_top_k_covers_corpus():
    rng = np.random.default_rng(7)
    q_f = rng.standard_normal((16, 128)).astype(np.float32)
    c_f = q_f + 0.3 * rng.standard_normal((16, 128)).astype(np.float32)
    q_b = pack_binary(q_f)
    c_b = pack_binary(c_f)

    q_norm = q_f / np.linalg.norm(q_f, axis=-1, keepdims=True)
    c_norm = c_f / np.linalg.norm(c_f, axis=-1, keepdims=True)
    expected = compute_retrieval_metrics(q_norm @ c_norm.T)
    actual = binary_rescore_retrieval(q_b, c_b, q_f, c_f, top_k_candidates=100)
    assert actual == expected


def test_evaluate_matryoshka_matrix_covers_all_dims_and_precisions():
    rng = np.random.default_rng(123)
    q = rng.standard_normal((32, 1024)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    c = q + 0.05 * rng.standard_normal((32, 1024)).astype(np.float32)
    c /= np.linalg.norm(c, axis=-1, keepdims=True)
    ranges = fit_int8_ranges(np.vstack([q, c]))
    matrix = evaluate_matryoshka_matrix(q, c, int8_ranges=ranges)
    for dim in (1024, 512, 256, 128):
        for prec in ("float32", "int8", "binary"):
            assert f"{dim}_{prec}" in matrix
    assert "1024_binary_rescore" in matrix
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
    passed_forced, forced_reasons = check_release_gates(
        report, base_image_text_r1=0.75, force_publish=True
    )
    assert passed_forced
    assert forced_reasons == reasons


def test_release_gates_enforce_all_thresholds():
    passing_report = {
        "image_text": {
            "1024_float32": {"R@1": 0.72, "R@5": 0.90},  # exact 0.03 drift boundary
            "1024_binary": {"R@5": 0.765},  # exact 0.85 * 0.90
            "1024_binary_rescore": {"R@5": 0.855},  # exact 0.95 * 0.90
            "256_float32": {"R@5": 0.81},  # exact 0.90 * 0.90
        },
        "has_nan": False,
        "roundtrip_ok": True,
    }
    passed, reasons = check_release_gates(passing_report, base_image_text_r1=0.75)
    assert passed and reasons == []

    failing_report = {
        "image_text": {
            "1024_float32": {"R@1": 0.74, "R@5": 0.90},
            "1024_binary": {"R@5": 0.70},
            "1024_binary_rescore": {"R@5": 0.80},
            "256_float32": {"R@5": 0.75},
        },
        "has_nan": True,
        "roundtrip_ok": False,
    }
    passed, reasons = check_release_gates(failing_report, base_image_text_r1=0.75)
    assert not passed
    assert len(reasons) == 5


def _make_tiny_model() -> OmniEmbedModel:
    config = OmniEmbedConfig(
        backbone_dim=32,
        embed_dim=1024,
        temporal_layers=1,
        temporal_heads=4,
        use_tiny_test_backbones=True,
        init_from_pretrained=False,
    )
    return OmniEmbedModel(config).eval()


def test_calibrate_model_int8_stores_ranges_on_config():
    model = _make_tiny_model()
    rng = np.random.default_rng(0)
    sample = rng.standard_normal((64, 1024)).astype(np.float32)
    sample /= np.linalg.norm(sample, axis=-1, keepdims=True)

    ranges = calibrate_model_int8(model, sample)
    assert ranges.shape == (2, 1024)
    assert ranges.dtype == np.float32
    assert model.config.int8_ranges is not None
    assert np.allclose(np.asarray(model.config.int8_ranges), ranges)

    # Calibrated model can now encode directly in int8
    inputs = {"input_ids": torch.randint(0, 100, (2, 8))}
    out = model.encode("text", inputs, dim=1024, precision="int8")
    assert out.dtype == np.int8 and out.shape == (2, 1024)

    with pytest.raises(ValueError):
        calibrate_model_int8(model, rng.standard_normal((16, 128)).astype(np.float32))


def test_benchmark_throughput_and_footprint_reports_exact_sizes():
    model = _make_tiny_model()
    sample = np.random.default_rng(1).standard_normal((32, 1024)).astype(np.float32)
    calibrate_model_int8(model, sample)

    inputs = {
        "text": {"input_ids": torch.randint(0, 100, (2, 8))},
        "image": {"pixel_values": torch.randn(2, 3, 16, 16)},
    }
    stats = benchmark_throughput_and_footprint(model, inputs, num_iters=2, warmup_iters=1)
    assert stats["has_nan"] is False
    assert stats["bytes_per_vector"]["1024_float32"] == 4096
    assert stats["bytes_per_vector"]["1024_int8"] == 1024
    assert stats["bytes_per_vector"]["1024_binary"] == 128
    assert stats["bytes_per_vector"]["128_binary"] == 16
    assert stats["modalities"]["text"]["items_per_sec"] > 0
    assert stats["modalities"]["image"]["ms_per_item"] >= 0


def test_cli_help_and_smoke_test(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "omni_embed.evaluation", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "omni-embed-eval" in proc.stdout

    out_path = tmp_path / "eval_report.json"
    code = main(["--smoke-test", "--output", str(out_path)])
    assert code == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert "image_text" in report
    assert "1024_binary_rescore" in report["image_text"]
    assert report["roundtrip_ok"] is True
    assert report["has_nan"] is False


def test_cli_checkpoint_calibrate_and_release_gate_exit_codes(tmp_path):
    model = _make_tiny_model()
    ckpt_dir = tmp_path / "ckpt"
    model.save_pretrained(ckpt_dir)

    rng = np.random.default_rng(99)
    q = rng.standard_normal((24, 1024)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    c = q + 0.05 * rng.standard_normal((24, 1024)).astype(np.float32)
    c /= np.linalg.norm(c, axis=-1, keepdims=True)
    npz_path = tmp_path / "eval_embeddings.npz"
    np.savez(npz_path, queries_f32=q, corpus_f32=c)

    out_ok = tmp_path / "ok.json"
    code_ok = main(
        [
            "--model-dir",
            str(ckpt_dir),
            "--embeddings-npz",
            str(npz_path),
            "--calibrate-int8",
            "--base-image-text-r1",
            "1.0",
            "--device",
            "cpu",
            "--output",
            str(out_ok),
        ]
    )
    assert code_ok == 0
    ok_report = json.loads(out_ok.read_text(encoding="utf-8"))
    assert ok_report["release_gates"]["passed"] is True
    reloaded = OmniEmbedModel.from_pretrained(ckpt_dir)
    assert reloaded.config.int8_ranges is not None

    # Use a noisy corpus so R@1 drops well below 0.97 with a valid base_image_text_r1=1.0.
    c_noisy = q + 2.0 * rng.standard_normal((24, 1024)).astype(np.float32)
    c_noisy /= np.linalg.norm(c_noisy, axis=-1, keepdims=True)
    fail_npz_path = tmp_path / "fail_embeddings.npz"
    np.savez(fail_npz_path, queries_f32=q, corpus_f32=c_noisy)

    out_fail = tmp_path / "fail.json"
    code_fail = main(
        [
            "--model-dir",
            str(ckpt_dir),
            "--embeddings-npz",
            str(fail_npz_path),
            "--base-image-text-r1",
            "1.0",
            "--device",
            "cpu",
            "--output",
            str(out_fail),
        ]
    )
    assert code_fail == 1
    fail_report = json.loads(out_fail.read_text(encoding="utf-8"))
    assert fail_report["release_gates"]["passed"] is False
    assert any("anchor drift" in r.lower() for r in fail_report["release_gates"]["reasons"])


def test_evaluate_matryoshka_matrix_dequantizes_anisotropic_int8():
    rng = np.random.default_rng(2026)
    # Strongly mean-shifted/anisotropic per-dimension offsets so raw int8 cosine collapses.
    mean_shift = rng.uniform(-0.08, 0.08, size=(1, 1024)).astype(np.float32)
    q = mean_shift + 0.015 * rng.standard_normal((64, 1024)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    c = q + 0.002 * rng.standard_normal((64, 1024)).astype(np.float32)
    c /= np.linalg.norm(c, axis=-1, keepdims=True)

    ranges = fit_int8_ranges(np.vstack([q, c]))
    matrix = evaluate_matryoshka_matrix(q, c, int8_ranges=ranges)
    assert matrix["1024_int8"]["R@1"] >= 0.90
    assert matrix["512_int8"]["R@1"] >= 0.90
    assert matrix["256_int8"]["R@1"] >= 0.90
    assert matrix["128_int8"]["R@1"] >= 0.90


def test_calibrate_model_int8_normalizes_and_rejects_non_finite():
    model = _make_tiny_model()
    rng = np.random.default_rng(11)
    unit = rng.standard_normal((64, 1024)).astype(np.float32)
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)

    # Unnormalized input (10x scale) should yield identical ranges to unit-normalized input.
    scaled = unit * 10.0
    ranges_from_scaled = calibrate_model_int8(model, scaled)
    expected_ranges = fit_int8_ranges(unit)
    assert np.allclose(ranges_from_scaled, expected_ranges, atol=1e-6)

    bad_nan = unit.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        calibrate_model_int8(model, bad_nan)

    bad_inf = unit.copy()
    bad_inf[1, 3] = np.inf
    with pytest.raises(ValueError, match="finite"):
        calibrate_model_int8(model, bad_inf)


def test_cli_detects_non_finite_embeddings_in_npz(tmp_path):
    model = _make_tiny_model()
    ckpt_dir = tmp_path / "ckpt_nan"
    model.save_pretrained(ckpt_dir)

    rng = np.random.default_rng(5)
    q = rng.standard_normal((16, 1024)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    c = q + 0.01 * rng.standard_normal((16, 1024)).astype(np.float32)
    c /= np.linalg.norm(c, axis=-1, keepdims=True)

    # Inject NaN into calibration_f32 only (q and c are finite).
    calib_nan = np.vstack([q, c]).copy()
    calib_nan[0, 0] = np.nan
    npz_path = tmp_path / "nan_calib.npz"
    np.savez(npz_path, queries_f32=q, corpus_f32=c, calibration_f32=calib_nan)

    out_path = tmp_path / "nan_report.json"
    code = main(
        [
            "--model-dir",
            str(ckpt_dir),
            "--embeddings-npz",
            str(npz_path),
            "--base-image-text-r1",
            "1.0",
            "--device",
            "cpu",
            "--output",
            str(out_path),
        ]
    )
    assert code == 1
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["has_nan"] is True
    assert report["release_gates"]["passed"] is False
    assert any("nan" in r.lower() for r in report["release_gates"]["reasons"])

    # Also verify non-finite query embedding triggers has_nan=True.
    q_nan = q.copy()
    q_nan[0, 5] = np.inf
    npz_q_path = tmp_path / "inf_q.npz"
    np.savez(npz_q_path, queries_f32=q_nan, corpus_f32=c)
    out_q_path = tmp_path / "inf_q_report.json"
    code_q = main(
        [
            "--model-dir",
            str(ckpt_dir),
            "--embeddings-npz",
            str(npz_q_path),
            "--base-image-text-r1",
            "1.0",
            "--device",
            "cpu",
            "--output",
            str(out_q_path),
        ]
    )
    assert code_q == 1
    report_q = json.loads(out_q_path.read_text(encoding="utf-8"))
    assert report_q["has_nan"] is True
    assert report_q["release_gates"]["passed"] is False
    assert any("nan" in r.lower() for r in report_q["release_gates"]["reasons"])


@pytest.mark.parametrize(
    "bad_base_r1",
    [float("nan"), float("inf"), float("-inf"), -0.1, 1.05, None],
)
def test_release_gates_reject_non_finite_or_out_of_range_base_r1(bad_base_r1):
    report = {
        "image_text": {
            "1024_float32": {"R@1": 0.80, "R@5": 0.90},
            "1024_binary": {"R@5": 0.80},
            "1024_binary_rescore": {"R@5": 0.88},
            "256_float32": {"R@5": 0.85},
        },
        "has_nan": False,
        "roundtrip_ok": True,
    }
    passed, reasons = check_release_gates(report, base_image_text_r1=bad_base_r1)
    assert not passed
    assert any("base_image_text_r1" in r for r in reasons)

    forced_passed, forced_reasons = check_release_gates(
        report,
        base_image_text_r1=bad_base_r1,
        force_publish=True,
    )
    assert forced_passed
    assert forced_reasons == reasons


