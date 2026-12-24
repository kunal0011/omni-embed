import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from omni_embed.gradcache import GradCacheStep
from omni_embed.losses import AnchorDistillationLoss, MatryoshkaBinarySigLIPLoss, SigLIPLoss


def test_matryoshka_binary_siglip_loss_decreases_for_aligned_pairs():
    torch.manual_seed(42)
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


def test_siglip_loss_matches_formula_and_clamps_scale():
    torch.manual_seed(1)
    loss_fn = SigLIPLoss(init_logit_scale=math.log(200.0), init_logit_bias=-2.5)
    u = F.normalize(torch.randn(6, 16), dim=-1)
    v = F.normalize(torch.randn(6, 16), dim=-1)

    actual = loss_fn(u, v)
    logits = (u @ v.T) * 100.0 + (-2.5)
    targets = 2.0 * torch.eye(6) - 1.0
    expected = -F.logsigmoid(targets * logits).sum() / 6.0
    assert torch.allclose(actual, expected, atol=1e-6)

    with pytest.raises(ValueError):
        loss_fn(u, v[:5])
    with pytest.raises(ValueError):
        loss_fn(u[:0], v[:0])


def test_matryoshka_binary_siglip_loss_ste_beta_and_zero_weight():
    torch.manual_seed(2)
    u = F.normalize(torch.randn(8, 1024), dim=-1, p=2).requires_grad_(True)
    v = F.normalize(torch.randn(8, 1024), dim=-1, p=2).requires_grad_(True)

    float_only = MatryoshkaBinarySigLIPLoss(
        matryoshka_dims=(128, 256, 512, 1024),
        binary_weight=0.0,
    )
    loss_float = float_only(u, v)
    expected = sum(
        float_only.siglip(
            F.normalize(u[:, :d], dim=-1),
            F.normalize(v[:, :d], dim=-1),
        )
        for d in (128, 256, 512, 1024)
    )
    assert torch.allclose(loss_float, expected, atol=1e-6)

    annealed = MatryoshkaBinarySigLIPLoss(
        matryoshka_dims=(128, 256, 512, 1024),
        binary_weight=0.5,
        ste_beta=2.0,
    )
    loss_annealed = annealed(u, v)
    loss_annealed.backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()
    assert annealed.siglip.logit_scale.grad is not None
    assert annealed.siglip.logit_bias.grad is not None

    with pytest.raises(ValueError):
        MatryoshkaBinarySigLIPLoss(binary_weight=-0.1)


def test_gradcache_non_divisible_batch_matches_all_grads_and_loss_params():
    torch.manual_seed(7)
    enc_a = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 1024))
    enc_b = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 1024))
    enc_a_gc = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 1024))
    enc_b_gc = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 1024))
    enc_a_gc.load_state_dict(enc_a.state_dict())
    enc_b_gc.load_state_dict(enc_b.state_dict())

    loss_fn = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(128, 256, 512, 1024), binary_weight=0.3)
    loss_fn_gc = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(128, 256, 512, 1024), binary_weight=0.3)
    loss_fn_gc.load_state_dict(loss_fn.state_dict())

    xa = torch.randn(10, 16)
    xb = torch.randn(10, 16)

    ua = F.normalize(enc_a(xa), dim=-1)
    ub = F.normalize(enc_b(xb), dim=-1)
    ref_loss = loss_fn(ua, ub)
    ref_loss.backward()

    gc = GradCacheStep(loss_fn=loss_fn_gc, chunk_size=4)
    gc_loss, metrics = gc.step(
        lambda b: F.normalize(enc_a_gc(b["x"]), dim=-1),
        lambda b: F.normalize(enc_b_gc(b["x"]), dim=-1),
        {"x": xa},
        {"x": xb},
    )
    assert abs(gc_loss - ref_loss.item()) < 1e-4
    assert abs(metrics["contrastive_loss"] - ref_loss.item()) < 1e-4
    assert metrics["distill_loss"] == 0.0
    for p1, p2 in zip(enc_a.parameters(), enc_a_gc.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)
    for p1, p2 in zip(enc_b.parameters(), enc_b_gc.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)
    for (n1, p1), (n2, p2) in zip(loss_fn.named_parameters(), loss_fn_gc.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)


def test_gradcache_with_distill_anchor_fn_matches_full_batch():
    torch.manual_seed(11)
    enc_a = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 1024))
    enc_b = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 1024))
    enc_a_gc = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 1024))
    enc_b_gc = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 1024))
    enc_a_gc.load_state_dict(enc_a.state_dict())
    enc_b_gc.load_state_dict(enc_b.state_dict())

    loss_fn = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(128, 256, 512, 1024), binary_weight=0.25)
    loss_fn_gc = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(128, 256, 512, 1024), binary_weight=0.25)
    loss_fn_gc.load_state_dict(loss_fn.state_dict())

    distill = AnchorDistillationLoss(weight=0.2)

    xa = torch.randn(10, 16)
    xb = torch.randn(10, 16)
    teacher = F.normalize(torch.randn(10, 1024), dim=-1)

    ua = F.normalize(enc_a(xa), dim=-1)
    ub = F.normalize(enc_b(xb), dim=-1)
    ref_contrastive = loss_fn(ua, ub)
    ref_distill = distill(ub, teacher)
    ref_total = ref_contrastive + ref_distill
    ref_total.backward()

    gc = GradCacheStep(loss_fn=loss_fn_gc, chunk_size=4)
    gc_total, metrics = gc.step(
        lambda b: F.normalize(enc_a_gc(b["x"]), dim=-1),
        lambda b: F.normalize(enc_b_gc(b["x"]), dim=-1),
        {"x": xa},
        {"x": xb, "teacher": teacher},
        distill_anchor_fn=lambda v_chunk, b_chunk: distill(v_chunk, b_chunk["teacher"]),
    )
    assert abs(gc_total - ref_total.item()) < 1e-4
    assert abs(metrics["contrastive_loss"] - ref_contrastive.item()) < 1e-4
    assert abs(metrics["distill_loss"] - ref_distill.item()) < 1e-4
    assert abs(metrics["loss"] - ref_total.item()) < 1e-4
    for p1, p2 in zip(enc_a.parameters(), enc_a_gc.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)
    for p1, p2 in zip(enc_b.parameters(), enc_b_gc.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)
    for p1, p2 in zip(loss_fn.parameters(), loss_fn_gc.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)


def test_gradcache_preserves_rng_dropout_parity():
    torch.manual_seed(21)
    enc_a = nn.Sequential(nn.Linear(16, 64), nn.Dropout(0.3), nn.Linear(64, 128))
    enc_b = nn.Sequential(nn.Linear(16, 64), nn.Dropout(0.3), nn.Linear(64, 128))
    enc_a_gc = nn.Sequential(nn.Linear(16, 64), nn.Dropout(0.3), nn.Linear(64, 128))
    enc_b_gc = nn.Sequential(nn.Linear(16, 64), nn.Dropout(0.3), nn.Linear(64, 128))
    enc_a_gc.load_state_dict(enc_a.state_dict())
    enc_b_gc.load_state_dict(enc_b.state_dict())

    loss_fn = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(64, 128), binary_weight=0.2)
    loss_fn_gc = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(64, 128), binary_weight=0.2)
    loss_fn_gc.load_state_dict(loss_fn.state_dict())

    xa = torch.randn(10, 16)
    xb = torch.randn(10, 16)

    # Chunked forward reference sharing the exact RNG draw order as Pass 1
    torch.manual_seed(999)
    ua = torch.cat([F.normalize(enc_a(xa[i : i + 4]), dim=-1) for i in range(0, 10, 4)], dim=0)
    ub = torch.cat([F.normalize(enc_b(xb[i : i + 4]), dim=-1) for i in range(0, 10, 4)], dim=0)
    ref_rng_after = torch.get_rng_state()
    ref_loss = loss_fn(ua, ub)
    ref_loss.backward()

    torch.manual_seed(999)
    gc = GradCacheStep(loss_fn=loss_fn_gc, chunk_size=4)
    gc_loss, _ = gc.step(
        lambda b: F.normalize(enc_a_gc(b["x"]), dim=-1),
        lambda b: F.normalize(enc_b_gc(b["x"]), dim=-1),
        {"x": xa},
        {"x": xb},
    )
    gc_rng_after = torch.get_rng_state()

    assert torch.equal(ref_rng_after, gc_rng_after)
    assert abs(gc_loss - ref_loss.item()) < 1e-4
    for p1, p2 in zip(enc_a.parameters(), enc_a_gc.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)
    for p1, p2 in zip(enc_b.parameters(), enc_b_gc.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)


def test_gradcache_works_under_bf16_autocast():
    torch.manual_seed(33)
    enc_a = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 128))
    enc_b = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 128))
    enc_a_gc = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 128))
    enc_b_gc = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 128))
    enc_a_gc.load_state_dict(enc_a.state_dict())
    enc_b_gc.load_state_dict(enc_b.state_dict())

    loss_fn = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(64, 128), binary_weight=0.5)
    loss_fn_gc = MatryoshkaBinarySigLIPLoss(matryoshka_dims=(64, 128), binary_weight=0.5)
    loss_fn_gc.load_state_dict(loss_fn.state_dict())
    distill = AnchorDistillationLoss(weight=0.2)

    xa = torch.randn(10, 16)
    xb = torch.randn(10, 16)
    teacher = F.normalize(torch.randn(10, 128), dim=-1)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ua = F.normalize(enc_a(xa), dim=-1)
        ub = F.normalize(enc_b(xb), dim=-1)
        ref_loss = loss_fn(ua, ub) + distill(ub, teacher)
    ref_loss.backward()

    gc = GradCacheStep(loss_fn=loss_fn_gc, chunk_size=4)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        gc_loss, metrics = gc.step(
            lambda b: F.normalize(enc_a_gc(b["x"]), dim=-1),
            lambda b: F.normalize(enc_b_gc(b["x"]), dim=-1),
            {"x": xa},
            {"x": xb, "teacher": teacher},
            distill_anchor_fn=lambda v_chunk, b_chunk: distill(v_chunk, b_chunk["teacher"]),
        )

    assert math.isfinite(gc_loss)
    assert math.isfinite(metrics["contrastive_loss"])
    assert math.isfinite(metrics["distill_loss"])
    assert abs(gc_loss - ref_loss.item()) < 5e-2
    for p1, p2 in zip(enc_a.parameters(), enc_a_gc.parameters()):
        assert p2.grad is not None and torch.isfinite(p2.grad).all()
        assert torch.allclose(p1.grad, p2.grad, atol=5e-2, rtol=5e-2)
    for p1, p2 in zip(enc_b.parameters(), enc_b_gc.parameters()):
        assert p2.grad is not None and torch.isfinite(p2.grad).all()
        assert torch.allclose(p1.grad, p2.grad, atol=5e-2, rtol=5e-2)


def test_gradcache_handles_frozen_encoder_and_metadata_keys():
    torch.manual_seed(5)
    enc_a = nn.Linear(16, 128)
    for p in enc_a.parameters():
        p.requires_grad_(False)
    enc_b = nn.Linear(16, 128)

    loss_fn = SigLIPLoss()
    seen_modalities: list[str] = []
    seen_tag_lengths: list[int] = []

    def encode_a(batch: dict) -> torch.Tensor:
        seen_modalities.append(batch["modality"])
        return F.normalize(enc_a(batch["x"]), dim=-1)

    def encode_b(batch: dict) -> torch.Tensor:
        seen_tag_lengths.append(len(batch["tags"]))
        return F.normalize(enc_b(batch["x"]), dim=-1)

    gc = GradCacheStep(loss_fn=loss_fn, chunk_size=3)
    loss, _ = gc.step(
        encode_a,
        encode_b,
        {"x": torch.randn(7, 16), "modality": "image"},
        {"x": torch.randn(7, 16), "tags": [f"t{i}" for i in range(7)]},
    )
    assert math.isfinite(loss)
    assert seen_modalities == ["image"] * 6
    assert seen_tag_lengths == [3, 3, 1, 3, 3, 1]
    assert all(p.grad is None for p in enc_a.parameters())
    assert all(p.grad is not None for p in enc_b.parameters())
    assert loss_fn.logit_scale.grad is not None
    assert loss_fn.logit_bias.grad is not None


def test_losses_execute_in_fp32_under_bf16_autocast():
    torch.manual_seed(123)
    # High logit scale (100.0) amplifies any bf16 matmul rounding error dramatically.
    siglip = SigLIPLoss(init_logit_scale=math.log(100.0), init_logit_bias=-10.0)
    mrl_loss = MatryoshkaBinarySigLIPLoss(
        matryoshka_dims=(128, 256, 512, 1024),
        binary_weight=0.5,
        init_logit_scale=math.log(100.0),
        init_logit_bias=-10.0,
    )
    distill = AnchorDistillationLoss(weight=0.2)

    u = F.normalize(torch.randn(16, 1024, dtype=torch.float32), dim=-1)
    v = F.normalize(torch.randn(16, 1024, dtype=torch.float32), dim=-1)

    ref_siglip = siglip(u, v)
    ref_mrl = mrl_loss(u, v)
    ref_distill = distill(u, v)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ac_siglip = siglip(u, v)
        ac_mrl = mrl_loss(u, v)
        ac_distill = distill(u, v)

    assert ac_siglip.dtype == torch.float32
    assert ac_mrl.dtype == torch.float32
    assert ac_distill.dtype == torch.float32
    assert torch.allclose(ac_siglip, ref_siglip, atol=1e-6)
    assert torch.allclose(ac_mrl, ref_mrl, atol=1e-6)
    assert torch.allclose(ac_distill, ref_distill, atol=1e-6)


def test_gradcache_validates_inputs():
    with pytest.raises(ValueError):
        GradCacheStep(loss_fn=SigLIPLoss(), chunk_size=0)

    gc = GradCacheStep(loss_fn=SigLIPLoss(), chunk_size=2)
    with pytest.raises(ValueError):
        gc.step(
            lambda b: b["x"],
            lambda b: b["x"],
            {"x": torch.randn(4, 8)},
            {"x": torch.randn(3, 8)},
        )
    with pytest.raises(ValueError):
        gc.step(
            lambda b: b["x"],
            lambda b: b["x"],
            {},
            {},
        )
