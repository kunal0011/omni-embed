"""Tests for OmniEmbed unified multimodal processor."""

from __future__ import annotations

from fractions import Fraction
from unittest.mock import MagicMock, patch

import av
import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from omni_embed import OmniEmbedConfig, OmniEmbedModel, OmniEmbedProcessor
from omni_embed.processing_omni_embed import (
    load_audio_waveform,
    load_video_frames,
    sample_frame_indices,
)


def _write_test_video(
    path,
    num_frames: int = 12,
    width: int = 64,
    height: int = 64,
    fps: int = 6,
    with_audio: bool = False,
    audio_sr: int = 48000,
) -> None:
    container = av.open(str(path), mode="w")
    vstream = container.add_stream("mpeg4", rate=fps)
    vstream.width = width
    vstream.height = height
    vstream.pix_fmt = "yuv420p"

    astream = None
    if with_audio:
        astream = container.add_stream("aac", rate=audio_sr)
        astream.layout = "mono"

    for i in range(num_frames):
        rgb = np.full((height, width, 3), fill_value=min(255, i * 20), dtype=np.uint8)
        vframe = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        for packet in vstream.encode(vframe):
            container.mux(packet)
    for packet in vstream.encode():
        container.mux(packet)

    if astream is not None:
        duration_sec = num_frames / fps
        total_samples = int(duration_sec * audio_sr)
        chunk = 1024
        t = np.arange(total_samples, dtype=np.float32) / audio_sr
        tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        for start in range(0, total_samples, chunk):
            samples = tone[start : start + chunk]
            if len(samples) == 0:
                continue
            aframe = av.AudioFrame.from_ndarray(samples[None, :], format="fltp", layout="mono")
            aframe.sample_rate = audio_sr
            aframe.pts = start
            aframe.time_base = Fraction(1, audio_sr)
            for packet in astream.encode(aframe):
                container.mux(packet)
        for packet in astream.encode():
            container.mux(packet)

    container.close()


def test_sample_frame_indices_handles_short_and_long_videos():
    assert sample_frame_indices(1, 8) == [0] * 8
    assert sample_frame_indices(4, 8) == [0, 0, 1, 1, 2, 2, 3, 3]
    idx = sample_frame_indices(100, 8)
    assert len(idx) == 8 and idx[0] == 0 and idx[-1] == 99
    assert all(0 <= i < 100 for i in idx)
    assert idx == sorted(idx)


def test_sample_frame_indices_rejects_invalid_counts():
    with pytest.raises(ValueError, match="num_frames"):
        sample_frame_indices(0, 8)
    with pytest.raises(ValueError, match="num_frames"):
        sample_frame_indices(-3, 8)
    with pytest.raises(ValueError, match="target_frames"):
        sample_frame_indices(5, 0)


def test_load_video_frames_from_pil_list():
    frames = [Image.new("RGB", (64, 64), color=(i * 20, 0, 0)) for i in range(3)]
    sampled, audio = load_video_frames(frames, num_frames=8)
    assert len(sampled) == 8 and audio is None
    assert all(isinstance(f, Image.Image) and f.mode == "RGB" for f in sampled)


def test_load_video_frames_from_numpy_array():
    arr = np.zeros((10, 32, 32, 3), dtype=np.uint8)
    arr[:, :, :, 0] = np.arange(10, dtype=np.uint8)[:, None, None] * 25
    sampled, audio = load_video_frames(arr, num_frames=4)
    assert len(sampled) == 4 and audio is None
    assert sampled[0].size == (32, 32)
    assert sampled[-1].getpixel((0, 0))[0] == 225


def test_load_video_frames_from_file_with_and_without_audio(tmp_path):
    video_path = tmp_path / "clip.mp4"
    _write_test_video(video_path, num_frames=12, fps=6, with_audio=True, audio_sr=48000)

    sampled, audio = load_video_frames(video_path, num_frames=6, extract_video_audio=False)
    assert len(sampled) == 6
    assert audio is None

    sampled_with_audio, extracted = load_video_frames(
        video_path, num_frames=6, extract_video_audio=True
    )
    assert len(sampled_with_audio) == 6
    assert extracted is not None
    assert extracted.dtype == np.float32
    assert extracted.ndim == 1
    assert extracted.shape[0] > 0


def test_load_video_frames_empty_source_raises():
    with pytest.raises(ValueError, match="at least 1 frame"):
        load_video_frames([], num_frames=4)


def test_load_audio_waveform_resamples_and_pads_or_crops(tmp_path):
    wav_path = tmp_path / "tone.wav"
    sr_in = 16000
    t = np.linspace(0, 1.0, sr_in, dtype=np.float32)
    sf.write(wav_path, np.sin(2 * np.pi * 440 * t), sr_in)
    wav = load_audio_waveform(wav_path, target_sr=48000, max_seconds=2.0)
    assert wav.dtype == np.float32 and wav.shape == (48000,)


def test_load_audio_waveform_stereo_crops_and_accepts_dict_and_ndarray(tmp_path):
    stereo_path = tmp_path / "stereo.wav"
    sr_in = 24000
    left = np.ones((sr_in * 3,), dtype=np.float32) * 0.25
    right = np.ones((sr_in * 3,), dtype=np.float32) * 0.75
    sf.write(stereo_path, np.stack([left, right], axis=-1), sr_in)

    wav = load_audio_waveform(stereo_path, target_sr=48000, max_seconds=1.5)
    assert wav.dtype == np.float32
    assert wav.shape == (int(48000 * 1.5),)
    assert np.allclose(wav[1000:-1000], 0.5, atol=0.05)

    # HuggingFace audio dict
    hf_audio = {"array": np.zeros((16000,), dtype=np.float64), "sampling_rate": 16000}
    out_dict = load_audio_waveform(hf_audio, target_sr=48000, max_seconds=1.0)
    assert out_dict.dtype == np.float32 and out_dict.shape == (48000,)

    # Raw 2D numpy array (channels-first vs samples-first handled cleanly)
    raw = np.zeros((48000, 2), dtype=np.float32)
    out_raw = load_audio_waveform(raw, target_sr=48000, max_seconds=0.5)
    assert out_raw.dtype == np.float32 and out_raw.shape == (24000,)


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


def test_processor_extract_video_audio_and_model_integration(tmp_path):
    video_path = tmp_path / "av.mp4"
    _write_test_video(video_path, num_frames=8, fps=4, with_audio=True, audio_sr=48000)

    proc = OmniEmbedProcessor.create_stub(image_size=32, max_length=16, sample_rate=48000)
    out_v = proc(videos=[video_path], num_frames=4, extract_video_audio=True)
    assert out_v["video_pixel_values"].shape == (1, 4, 3, 32, 32)
    assert "audio_features" in out_v
    assert out_v["audio_features"].ndim == 4 and out_v["audio_features"].shape[0] == 1

    # End-to-end check with OmniEmbedModel (tiny test backbones)
    cfg = OmniEmbedConfig(
        backbone_dim=64,
        embed_dim=1024,
        temporal_layers=1,
        temporal_heads=4,
        init_from_pretrained=False,
        use_tiny_test_backbones=True,
    )
    model = OmniEmbedModel(cfg).eval()
    t_out = proc(text=["hello world"])
    i_out = proc(images=[Image.new("RGB", (32, 32))])
    a_out = proc(audios=[np.zeros(48000, dtype=np.float32)])

    assert model.encode("text", t_out, dim=256).shape == (1, 256)
    assert model.encode("image", i_out, dim=256).shape == (1, 256)
    assert model.encode("video", out_v, dim=256, fuse_audio=True).shape == (1, 256)
    assert model.encode("audio", a_out, dim=256).shape == (1, 256)


def test_processor_save_and_from_pretrained_roundtrip(tmp_path):
    proc = OmniEmbedProcessor.create_stub(image_size=32, max_length=16, sample_rate=48000)
    save_dir = tmp_path / "proc"
    proc.save_pretrained(save_dir)

    reloaded = OmniEmbedProcessor.from_pretrained(save_dir)
    out_t = reloaded(text=["stub roundtrip"])
    assert out_t["input_ids"].shape == (1, 16)
    out_i = reloaded(images=[Image.new("RGB", (40, 40))])
    assert out_i["pixel_values"].shape == (1, 3, 32, 32)
    out_a = reloaded(audios=[np.zeros(48000, dtype=np.float32)])
    assert out_a["input_features"].ndim == 4 and out_a["input_features"].shape[0] == 1


def test_processor_from_pretrained_real_backends_branch():
    mock_tok = MagicMock(return_value={"input_ids": torch.zeros((1, 4), dtype=torch.long)})
    mock_img = MagicMock()
    mock_aud = MagicMock()

    with (
        patch(
            "omni_embed.processing_omni_embed.AutoTokenizer.from_pretrained",
            return_value=mock_tok,
        ) as p_tok,
        patch(
            "omni_embed.processing_omni_embed.AutoImageProcessor.from_pretrained",
            return_value=mock_img,
        ) as p_img,
        patch(
            "omni_embed.processing_omni_embed.AutoFeatureExtractor.from_pretrained",
            return_value=mock_aud,
        ) as p_aud,
    ):
        proc = OmniEmbedProcessor.from_pretrained(
            vision_text_backbone="google/siglip2-base-patch16-224",
            audio_backbone="laion/clap-htsat-unfused",
        )

    assert proc.tokenizer is mock_tok
    assert proc.image_processor is mock_img
    assert proc.audio_feature_extractor is mock_aud
    p_tok.assert_called_once_with("google/siglip2-base-patch16-224")
    p_img.assert_called_once_with("google/siglip2-base-patch16-224")
    p_aud.assert_called_once_with("laion/clap-htsat-unfused")
    assert proc(text=["x"])["input_ids"].shape == (1, 4)
    with pytest.raises(ValueError, match="return_tensors"):
        proc(text=["x"], return_tensors="tf")


def test_processor_register_for_auto_class_and_from_pretrained_kwargs():
    orig_auto_class = OmniEmbedProcessor._auto_class
    try:
        OmniEmbedProcessor.register_for_auto_class("AutoProcessor")
        assert OmniEmbedProcessor._auto_class == "AutoProcessor"
        with pytest.raises(ValueError, match="not a valid auto class"):
            OmniEmbedProcessor.register_for_auto_class("NotARealAutoClass")
    finally:
        OmniEmbedProcessor._auto_class = orig_auto_class

    mock_tok = MagicMock()
    mock_img = MagicMock()
    mock_aud = MagicMock()
    with (
        patch(
            "omni_embed.processing_omni_embed.AutoTokenizer.from_pretrained",
            return_value=mock_tok,
        ) as p_tok,
        patch(
            "omni_embed.processing_omni_embed.AutoImageProcessor.from_pretrained",
            return_value=mock_img,
        ) as p_img,
        patch(
            "omni_embed.processing_omni_embed.AutoFeatureExtractor.from_pretrained",
            return_value=mock_aud,
        ) as p_aud,
    ):
        OmniEmbedProcessor.from_pretrained(
            vision_text_backbone="google/siglip2-base-patch16-224",
            audio_backbone="laion/clap-htsat-unfused",
            cache_dir="/tmp/hf-cache",
            local_files_only=True,
            revision="main",
            token="tok",
            trust_remote_code=True,
            _from_auto=True,
        )

    expected_kwargs = {
        "cache_dir": "/tmp/hf-cache",
        "local_files_only": True,
        "revision": "main",
        "token": "tok",
    }
    p_tok.assert_called_once_with("google/siglip2-base-patch16-224", **expected_kwargs)
    p_img.assert_called_once_with("google/siglip2-base-patch16-224", **expected_kwargs)
    p_aud.assert_called_once_with("laion/clap-htsat-unfused", **expected_kwargs)


def test_processor_empty_audio_guard_with_real_clap_extractor(tmp_path):
    from transformers import ClapFeatureExtractor

    clap_fe = ClapFeatureExtractor(sampling_rate=48000, truncation="rand_trunc")
    proc = OmniEmbedProcessor.create_stub(image_size=32, max_length=16, sample_rate=48000)
    proc.audio_feature_extractor = clap_fe

    # Standalone empty audio raises cleanly instead of ZeroDivisionError in CLAP.
    with pytest.raises(ValueError, match="Empty audio waveform"):
        proc(audios=[np.zeros(0, dtype=np.float32)])

    # Empty audio stream inside a video batch falls back to silence cleanly.
    video_with_audio = tmp_path / "with_audio.mp4"
    video_no_audio = tmp_path / "no_audio.mp4"
    _write_test_video(video_with_audio, num_frames=4, fps=4, with_audio=True, audio_sr=48000)
    _write_test_video(video_no_audio, num_frames=4, fps=4, with_audio=False)

    from pathlib import Path

    orig_load = load_video_frames

    def _mock_load(video_source, **kwargs):
        frames, audio = orig_load(video_source, **kwargs)
        if Path(video_source) == video_no_audio:
            return frames, np.zeros(0, dtype=np.float32)
        return frames, audio

    with patch("omni_embed.processing_omni_embed.load_video_frames", side_effect=_mock_load):
        out = proc(
            videos=[video_with_audio, video_no_audio],
            num_frames=4,
            extract_video_audio=True,
        )

    assert out["video_pixel_values"].shape == (2, 4, 3, 32, 32)
    assert out["audio_features"].shape == (2, 1, 1001, 64)


def test_load_video_frames_lazy_decoding_known_and_unknown_counts():
    class _FakeFrame:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.converted = 0

        def to_image(self) -> Image.Image:
            self.converted += 1
            return Image.new("RGB", (8, 8), color=(self.idx % 256, 0, 0))

    # Case 1: Known frame count (100) decodes only the 8 sampled indices.
    frames_100 = [_FakeFrame(i) for i in range(100)]
    container = MagicMock()
    container.streams.video = [MagicMock(frames=100)]
    container.streams.audio = []
    container.decode.return_value = iter(frames_100)
    with patch("omni_embed.processing_omni_embed.av.open", return_value=container):
        sampled, audio = load_video_frames("fake_100.mp4", num_frames=8)
    assert len(sampled) == 8 and audio is None
    assert sum(f.converted for f in frames_100) == 8

    # Case 2: Over-reported frame count (header says 10, only 8 exist) falls back safely.
    frames_8 = [_FakeFrame(i) for i in range(8)]
    container_over = MagicMock()
    container_over.streams.video = [MagicMock(frames=10)]
    container_over.streams.audio = []
    container_over.decode.return_value = iter(frames_8)
    with patch("omni_embed.processing_omni_embed.av.open", return_value=container_over):
        sampled_over, _ = load_video_frames("fake_over.mp4", num_frames=6)
    assert len(sampled_over) == 6
    assert all(isinstance(img, Image.Image) for img in sampled_over)

    # Case 3: Unknown frame count (0) uses bounded stride-doubling buffer.
    frames_500 = [_FakeFrame(i) for i in range(500)]
    container_unk = MagicMock()
    container_unk.streams.video = [MagicMock(frames=0)]
    container_unk.streams.audio = []
    container_unk.decode.return_value = iter(frames_500)
    with patch("omni_embed.processing_omni_embed.av.open", return_value=container_unk):
        sampled_unk, _ = load_video_frames("fake_unknown.mp4", num_frames=8)
    assert len(sampled_unk) == 8
    total_converted = sum(f.converted for f in frames_500)
    assert total_converted < 500


def test_to_mono_empty_and_normalize_video_batch_variants():
    empty_stereo = np.zeros((0, 2), dtype=np.float32)
    out_audio = load_audio_waveform(empty_stereo, target_sr=48000, max_seconds=1.0)
    assert out_audio.dtype == np.float32
    assert out_audio.shape == (0,)
    assert not np.isnan(out_audio).any()

    proc = OmniEmbedProcessor.create_stub(image_size=32, max_length=16, sample_rate=48000)

    # Single video passed as list of 3D [H, W, C] numpy frames.
    single_np_frames = [np.zeros((24, 24, 3), dtype=np.uint8) for _ in range(5)]
    out_single = proc(videos=single_np_frames, num_frames=4)
    assert out_single["video_pixel_values"].shape == (1, 4, 3, 32, 32)

    # Batched 5D numpy array [B, T, H, W, C].
    batched_np = np.zeros((2, 6, 24, 24, 3), dtype=np.uint8)
    out_batch = proc(videos=batched_np, num_frames=4)
    assert out_batch["video_pixel_values"].shape == (2, 4, 3, 32, 32)

    # Empty 5D batch raises ValueError.
    with pytest.raises(ValueError, match="must not be empty"):
        proc(videos=np.zeros((0, 4, 24, 24, 3), dtype=np.uint8), num_frames=4)
