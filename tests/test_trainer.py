from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from peft import PeftModel

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.modeling_omni_embed import OmniEmbedModel
from omni_embed.trainer import (
    OmniEmbedTrainer,
    TrainConfig,
    _build_model_from_config,
    _build_processor_from_config,
    main,
)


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


def test_stage2_ste_beta_annealing_schedule(tmp_path: Path):
    cfg = TrainConfig(
        stage=2,
        max_steps=6,
        lr=5e-4,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        binary_weight=0.5,
        ste_beta_start=1.0,
        ste_beta_end=10.0,
        distill_weight=0.0,
        lora_r=4,
        lora_alpha=8,
        checkpoint_dir=str(tmp_path / "ckpt_beta"),
        save_every_steps=10,
    )
    trainer = OmniEmbedTrainer(model=_tiny_model(), config=cfg, batcher=_synthetic_batcher(10))
    # First half: steps 0, 1, 2 anneal linearly from 1.0 to 10.0
    assert trainer.compute_ste_beta(0) == pytest.approx(1.0)
    assert trainer.compute_ste_beta(1) == pytest.approx(5.5)
    assert trainer.compute_ste_beta(2) == pytest.approx(10.0)
    # Second half: steps 3, 4, 5 switch to hard STE (None)
    assert trainer.compute_ste_beta(3) is None
    assert trainer.compute_ste_beta(4) is None
    assert trainer.compute_ste_beta(5) is None


def test_stage2_lora_anchor_snapshot_and_resume(tmp_path: Path):
    torch.manual_seed(0)
    model = _tiny_model()
    orig_text_weight = model.text_encoder.block.q_proj.weight.detach().clone()

    cfg = TrainConfig(
        stage=2,
        max_steps=2,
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
        checkpoint_dir=str(tmp_path / "ckpt_s2_resume"),
        save_every_steps=2,
    )
    trainer = OmniEmbedTrainer(model=model, config=cfg, batcher=_synthetic_batcher(10))
    assert isinstance(model.text_encoder, PeftModel)
    assert isinstance(model.vision_encoder, PeftModel)
    assert trainer.anchor_teacher is not None
    assert all(not p.requires_grad for p in trainer.anchor_teacher.parameters())

    # Base weights must remain frozen; LoRA weights must be trainable.
    base_weight_param = model.text_encoder.base_model.model.block.q_proj.base_layer.weight
    assert not base_weight_param.requires_grad
    assert torch.equal(base_weight_param.detach(), orig_text_weight)

    trainer.train()
    saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    saved_teacher = {
        k: v.detach().clone() for k, v in trainer.anchor_teacher.state_dict().items()
    }

    # Resume into a fresh model and verify LoRA + teacher state restore identically.
    cfg.max_steps = 4
    resumed_model = _tiny_model()
    resumed = OmniEmbedTrainer(model=resumed_model, config=cfg, batcher=_synthetic_batcher(10))
    assert resumed.load_latest_checkpoint() == 2
    for key, expected in saved_state.items():
        assert torch.allclose(resumed_model.state_dict()[key], expected)
    assert resumed.anchor_teacher is not None
    for key, expected in saved_teacher.items():
        assert torch.allclose(resumed.anchor_teacher.state_dict()[key], expected)

    metrics = resumed.train()
    assert metrics["global_step"] == 4
    assert metrics["ste_beta"] is None


def test_atomic_checkpoint_ignores_tmp_and_cleans_stale_tmp(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt"
    cfg = TrainConfig(
        stage=1,
        max_steps=2,
        lr=1e-3,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        checkpoint_dir=str(ckpt_dir),
        save_every_steps=2,
    )
    trainer = OmniEmbedTrainer(model=_tiny_model(), config=cfg, batcher=_synthetic_batcher(4))
    trainer.save_checkpoint(2)

    # Create a newer incomplete .tmp directory simulating a crashed save.
    stale_tmp = ckpt_dir / "step_00000004.tmp"
    stale_tmp.mkdir(parents=True)
    (stale_tmp / "trainer_state.pt").write_bytes(b"corrupt")

    resumed = OmniEmbedTrainer(model=_tiny_model(), config=cfg, batcher=_synthetic_batcher(4))
    assert resumed.load_latest_checkpoint() == 2

    # Saving step 4 must replace the stale .tmp dir cleanly with no .tmp left behind.
    saved_path = trainer.save_checkpoint(4)
    assert saved_path == ckpt_dir / "step_00000004"
    assert not stale_tmp.exists()
    assert (saved_path / "trainer_state.pt").exists()


def test_hf_checkpoint_sync_called_when_configured(tmp_path: Path):
    cfg = TrainConfig(
        stage=1,
        max_steps=2,
        lr=1e-3,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        checkpoint_dir=str(tmp_path / "ckpt"),
        save_every_steps=2,
        hf_checkpoint_repo="kunal0011/omni-embed-v1",
    )
    trainer = OmniEmbedTrainer(model=_tiny_model(), config=cfg, batcher=_synthetic_batcher(4))
    mock_api = MagicMock()
    with patch("huggingface_hub.HfApi", return_value=mock_api):
        ckpt_path = trainer.save_checkpoint(2)

    mock_api.upload_folder.assert_called_once()
    kwargs = mock_api.upload_folder.call_args.kwargs
    assert kwargs["folder_path"] == str(ckpt_path)
    assert kwargs["repo_id"] == "kunal0011/omni-embed-v1"


def test_yaml_configs_load_valid_train_configs():
    repo_root = Path(__file__).resolve().parents[1]
    expected = {
        "smoke_cpu.yaml": {"stage": 1, "precision": "fp32"},
        "stage1_a100_40gb.yaml": {
            "stage": 1,
            "precision": "bf16",
            "chunk_size": 64,
            "virtual_batch_size": 256,
            "video_batch_size": 128,
        },
        "stage1_a100_80gb.yaml": {
            "stage": 1,
            "precision": "bf16",
            "chunk_size": 128,
            "virtual_batch_size": 2048,
        },
        "stage2_qat_a100.yaml": {
            "stage": 2,
            "precision": "bf16",
            "lora_r": 16,
            "binary_weight": 0.5,
            "distill_weight": 0.2,
        },
    }
    for filename, checks in expected.items():
        cfg = TrainConfig.from_yaml(repo_root / "configs" / filename)
        assert cfg.hf_checkpoint_repo is None
        for key, value in checks.items():
            assert getattr(cfg, key) == value, f"{filename}: expected {key}={value!r}"


def test_build_processor_and_cli_smoke(tmp_path: Path):
    model = _tiny_model()
    real_cfg = TrainConfig(
        stage=1,
        use_tiny_test_backbones=False,
        checkpoint_dir=str(tmp_path / "unused"),
    )
    with patch("omni_embed.trainer.OmniEmbedProcessor.from_pretrained") as mock_fp:
        _build_processor_from_config(real_cfg, model)
        mock_fp.assert_called_once_with(
            vision_text_backbone=model.config.vision_text_backbone,
            audio_backbone=model.config.audio_backbone,
        )

    smoke_cfg_path = tmp_path / "smoke.yaml"
    smoke_cfg_path.write_text(
        f"""
stage: 1
max_steps: 2
lr: 1.0e-3
warmup_steps: 1
precision: fp32
chunk_size: 4
virtual_batch_size: 8
checkpoint_dir: {tmp_path / "cli_ckpt"}
save_every_steps: 2
use_tiny_test_backbones: true
backbone_dim: 64
embed_dim: 1024
""".strip(),
        encoding="utf-8",
    )
    with patch(
        "omni_embed.trainer.build_streaming_dataloader",
        return_value=_synthetic_batcher(4),
    ):
        rc = main(["--config", str(smoke_cfg_path), "--device", "cpu"])
    assert rc == 0
    assert (tmp_path / "cli_ckpt" / "step_00000002" / "trainer_state.pt").exists()
    assert (tmp_path / "cli_ckpt" / "final_model" / "config.json").exists()


def test_stage1_freezes_text_and_vision_backbones(tmp_path: Path):
    cfg = TrainConfig(
        stage=1,
        max_steps=1,
        lr=1e-3,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        checkpoint_dir=str(tmp_path / "ckpt_freeze"),
        save_every_steps=1,
    )
    model = _tiny_model()
    OmniEmbedTrainer(model=model, config=cfg, batcher=_synthetic_batcher(2))

    assert all(not p.requires_grad for p in model.text_encoder.parameters())
    assert all(not p.requires_grad for p in model.vision_encoder.parameters())
    for module in (
        model.text_proj,
        model.vision_proj,
        model.video_adapter,
        model.audio_encoder,
        model.audio_proj,
    ):
        assert any(p.requires_grad for p in module.parameters())


def test_stage1_to_stage2_handoff_all_init_checkpoint_formats(tmp_path: Path):
    torch.manual_seed(7)
    s1_dir = tmp_path / "s1_ckpt"
    s1_cfg = TrainConfig(
        stage=1,
        max_steps=2,
        lr=1e-3,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        checkpoint_dir=str(s1_dir),
        save_every_steps=2,
        use_tiny_test_backbones=True,
        backbone_dim=64,
        embed_dim=1024,
    )
    s1_model = _tiny_model()
    s1_trainer = OmniEmbedTrainer(model=s1_model, config=s1_cfg, batcher=_synthetic_batcher(4))
    s1_trainer.train()
    final_dir = s1_trainer.save_final_model()

    # Check saved trainer_state.pt embeds offline-safe model_config.
    state_file = s1_dir / "step_00000002" / "trainer_state.pt"
    saved = torch.load(state_file, map_location="cpu", weights_only=False)
    assert saved["model_config"]["init_from_pretrained"] is False

    # Capture Stage 1 trained text encoder reference output.
    s1_model.eval()
    probe_ids = torch.randint(0, 100, (4, 12))
    with torch.no_grad():
        s1_text_emb = s1_model.encode_text(input_ids=probe_ids)

    init_sources = [
        final_dir,
        s1_dir / "step_00000002",
        state_file,
        s1_dir,
    ]
    for source in init_sources:
        s2_cfg = TrainConfig(
            stage=2,
            max_steps=2,
            lr=5e-4,
            warmup_steps=1,
            precision="fp32",
            chunk_size=4,
            virtual_batch_size=8,
            binary_weight=0.5,
            distill_weight=0.2,
            lora_r=4,
            lora_alpha=8,
            checkpoint_dir=str(tmp_path / f"s2_{source.name}"),
            save_every_steps=2,
            init_checkpoint=str(source),
            use_tiny_test_backbones=True,
            backbone_dim=64,
            embed_dim=1024,
        )
        s2_model = _build_model_from_config(s2_cfg)
        s2_trainer = OmniEmbedTrainer(
            model=s2_model,
            config=s2_cfg,
            batcher=_synthetic_batcher(4),
        )
        assert s2_trainer.anchor_teacher is not None
        with torch.no_grad():
            teacher_emb = s2_trainer.anchor_teacher(input_ids=probe_ids)
        assert torch.allclose(teacher_emb, s1_text_emb, atol=1e-5), f"Mismatch for {source}"

    # Stage 2 save_final_model(merge_lora=True) exports a plain merged HF directory.
    s2_merged_dir = s2_trainer.save_final_model(merge_lora=True, in_place=False)
    assert isinstance(s2_model.text_encoder, PeftModel)
    reloaded_s2 = _build_model_from_config(
        TrainConfig(stage=2, init_checkpoint=str(s2_merged_dir), precision="fp32")
    )
    assert not isinstance(reloaded_s2.text_encoder, PeftModel)
    assert not isinstance(reloaded_s2.vision_encoder, PeftModel)


def test_stage2_active_distill_loss_and_stage_mismatch_raises(tmp_path: Path):
    torch.manual_seed(11)
    ckpt_dir = tmp_path / "stage_mismatch"
    s1_cfg = TrainConfig(
        stage=1,
        max_steps=1,
        lr=1e-3,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        checkpoint_dir=str(ckpt_dir),
        save_every_steps=1,
    )
    s1_trainer = OmniEmbedTrainer(model=_tiny_model(), config=s1_cfg, batcher=_synthetic_batcher(2))
    s1_trainer.train()

    # Loading a Stage 1 checkpoint into a Stage 2 trainer must raise ValueError.
    s2_mismatch_cfg = TrainConfig(
        stage=2,
        max_steps=2,
        lr=5e-4,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        binary_weight=0.5,
        distill_weight=0.2,
        lora_r=4,
        lora_alpha=8,
        checkpoint_dir=str(ckpt_dir),
        save_every_steps=2,
    )
    s2_mismatch = OmniEmbedTrainer(
        model=_tiny_model(),
        config=s2_mismatch_cfg,
        batcher=_synthetic_batcher(4),
    )
    with pytest.raises(ValueError, match="stage 1"):
        s2_mismatch.load_latest_checkpoint()

    # Active distillation: step 0 updates LoRA/proj away from teacher; step 1 has distill_loss > 0.
    s2_dir = tmp_path / "s2_distill"
    s2_cfg = TrainConfig(
        stage=2,
        max_steps=2,
        lr=1e-2,
        warmup_steps=1,
        precision="fp32",
        chunk_size=4,
        virtual_batch_size=8,
        binary_weight=0.5,
        distill_weight=0.2,
        lora_r=4,
        lora_alpha=8,
        checkpoint_dir=str(s2_dir),
        save_every_steps=2,
    )
    s2_trainer = OmniEmbedTrainer(model=_tiny_model(), config=s2_cfg, batcher=_synthetic_batcher(4))
    metrics = s2_trainer.train()
    assert metrics["distill_loss"] > 0.0

    # Passing an unmerged Stage 2 trainer_state.pt as init_checkpoint must raise ValueError.
    with pytest.raises(ValueError, match="unmerged LoRA"):
        _build_model_from_config(
            TrainConfig(
                stage=2,
                precision="fp32",
                init_checkpoint=str(s2_dir / "step_00000002"),
            )
        )
