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


def test_encode_int8_uncalibrated_raises():
    model = OmniEmbedModel(_tiny_config()).eval()
    x = torch.randint(0, 100, (2, 8))
    with pytest.raises(RuntimeError, match="int8_ranges"):
        model.encode("text", {"input_ids": x}, dim=256, precision="int8")


def test_video_adapter_zero_gate_starts_at_mean_pooling():
    adapter = TemporalVideoAdapter(hidden_dim=64, max_frames=8, num_layers=2, num_heads=4).eval()
    frames = torch.randn(2, 5, 64)
    assert torch.allclose(adapter(frames), frames.mean(dim=1), atol=1e-6)


def test_encode_video_subsamples_beyond_max_video_frames():
    model = OmniEmbedModel(_tiny_config()).eval()
    long_vid = torch.randn(2, 24, 3, 32, 32)
    emb = model.encode_video(long_vid)
    assert emb.shape == (2, 1024)
    assert torch.allclose(torch.linalg.norm(emb, dim=-1), torch.ones(2), atol=1e-5)


def test_encode_all_modalities_and_invalid_modality():
    model = OmniEmbedModel(_tiny_config()).eval()
    assert model.encode("text", {"input_ids": torch.randint(0, 100, (2, 8))}, dim=128).shape == (
        2,
        128,
    )
    assert model.encode("image", {"pixel_values": torch.randn(2, 3, 32, 32)}, dim=256).shape == (
        2,
        256,
    )
    assert model.encode("audio", {"input_features": torch.randn(2, 1, 64, 64)}, dim=512).shape == (
        2,
        512,
    )
    with pytest.raises(ValueError, match="Unsupported modality"):
        model.encode("smell", {})


def test_real_clap_audio_model_extracts_pre_projection_pooled_features():
    from transformers import ClapAudioConfig, ClapAudioModel

    audio_cfg = ClapAudioConfig(
        num_mel_bins=16,
        spec_size=32,
        patch_size=4,
        patch_stride=[4, 4],
        patch_embeds_hidden_size=16,
        depths=[1, 1],
        num_attention_heads=[2, 2],
        window_size=4,
        hidden_size=32,
    )
    # Use Siglip tiny configs so real transformers backbones build quickly on CPU.
    from transformers import SiglipTextConfig, SiglipVisionConfig

    text_cfg = SiglipTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=16,
    )
    vision_cfg = SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=32,
        patch_size=16,
    )
    cfg = OmniEmbedConfig(
        backbone_dim=32,
        embed_dim=1024,
        temporal_layers=1,
        temporal_heads=4,
        init_from_pretrained=False,
        use_tiny_test_backbones=False,
        text_config=text_cfg.to_dict(),
        vision_config=vision_cfg.to_dict(),
        audio_config=audio_cfg.to_dict(),
    )
    model = OmniEmbedModel(cfg).eval()
    assert isinstance(model.audio_encoder, ClapAudioModel)
    aud = torch.randn(2, 1, 32, 16)
    pooled = model.audio_encoder(input_features=aud).pooler_output
    assert pooled.shape == (2, 32)
    emb = model.encode_audio(aud)
    assert emb.shape == (2, 1024)
    assert torch.allclose(torch.linalg.norm(emb, dim=-1), torch.ones(2), atol=1e-5)


def test_lora_merge_preserves_eval_outputs():
    model = OmniEmbedModel(_tiny_config()).eval()
    model.freeze_anchor()
    model.apply_stage2_lora(r=4, alpha=8, dropout=0.0)
    x = torch.randint(0, 100, (2, 8))
    img = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        # Perturb lora_B so LoRA actually contributes non-zero delta.
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(0.05)
        t_before = model.encode_text(x)
        i_before = model.encode_image(img)
    model.merge_and_unload_lora()
    model.eval()
    with torch.no_grad():
        t_after = model.encode_text(x)
        i_after = model.encode_image(img)
    assert torch.allclose(t_before, t_after, atol=1e-5)
    assert torch.allclose(i_before, i_after, atol=1e-5)


def test_real_siglip_lora_excludes_head_attention_out_proj_and_merges_cleanly():
    from transformers import ClapAudioConfig, SiglipTextConfig, SiglipVisionConfig

    audio_cfg = ClapAudioConfig(
        num_mel_bins=16,
        spec_size=32,
        patch_size=4,
        patch_stride=[4, 4],
        patch_embeds_hidden_size=16,
        depths=[1, 1],
        num_attention_heads=[2, 2],
        window_size=4,
        hidden_size=32,
    )
    text_cfg = SiglipTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=16,
    )
    vision_cfg = SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=32,
        patch_size=16,
    )
    cfg = OmniEmbedConfig(
        backbone_dim=32,
        embed_dim=1024,
        temporal_layers=1,
        temporal_heads=4,
        init_from_pretrained=False,
        use_tiny_test_backbones=False,
        text_config=text_cfg.to_dict(),
        vision_config=vision_cfg.to_dict(),
        audio_config=audio_cfg.to_dict(),
    )
    model = OmniEmbedModel(cfg).eval()
    model.freeze_anchor()
    model.apply_stage2_lora(r=4, alpha=8, dropout=0.0)

    vision_lora_names = [
        name for name, _ in model.vision_encoder.named_parameters() if "lora_" in name
    ]
    assert vision_lora_names, "Expected LoRA parameters on vision encoder self-attention layers"
    assert not any("head.attention.out_proj" in name for name in vision_lora_names)
    assert any("encoder.layers.0.self_attn.out_proj" in name for name in vision_lora_names)

    x = torch.randint(0, 100, (2, 8))
    img = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(0.05)
        t_before = model.encode_text(x)
        i_before = model.encode_image(img)

    model.merge_and_unload_lora()
    model.eval()
    with torch.no_grad():
        t_after = model.encode_text(x)
        i_after = model.encode_image(img)

    assert torch.allclose(t_before, t_after, atol=1e-5)
    assert torch.allclose(i_before, i_after, atol=1e-5)
