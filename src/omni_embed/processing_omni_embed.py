"""Unified multimodal processor for OmniEmbed (text, image, video, audio)."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import av
import numpy as np
import soundfile as sf
import torch
from PIL import Image
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoImageProcessor, AutoTokenizer

PROCESSOR_CONFIG_FILENAME = "omni_embed_processor_config.json"
DEFAULT_VISION_TEXT_BACKBONE = "google/siglip2-base-patch16-224"
DEFAULT_AUDIO_BACKBONE = "laion/clap-htsat-unfused"
_FORWARDED_HUB_KWARGS = (
    "cache_dir",
    "force_download",
    "local_files_only",
    "proxies",
    "revision",
    "token",
)


def sample_frame_indices(num_frames: int, target_frames: int) -> list[int]:
    """Uniformly sample ``target_frames`` indices from ``[0, num_frames - 1]``."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    if target_frames <= 0:
        raise ValueError(f"target_frames must be positive, got {target_frames}.")
    if num_frames == 1:
        return [0] * target_frames

    raw = np.linspace(0, num_frames - 1, target_frames)
    indices = np.clip(np.round(raw).astype(int), 0, num_frames - 1)
    return indices.tolist()


def _to_mono_float32(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        # Handle both (channels, samples) and (samples, channels).
        axis = 0 if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0] else 1
        return np.ascontiguousarray(arr.mean(axis=axis), dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D audio waveform, got shape {arr.shape}.")


def _resample_and_crop(
    waveform: np.ndarray,
    source_sr: int,
    target_sr: int,
    max_seconds: float | None,
) -> np.ndarray:
    if source_sr <= 0:
        raise ValueError(f"source_sr must be positive, got {source_sr}.")
    if target_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}.")

    mono = _to_mono_float32(waveform)
    if source_sr != target_sr and mono.size > 0:
        g = math.gcd(int(source_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(source_sr) // g
        mono = resample_poly(mono, up, down).astype(np.float32)

    if max_seconds is not None:
        if max_seconds <= 0:
            raise ValueError(f"max_seconds must be positive, got {max_seconds}.")
        max_samples = round(max_seconds * target_sr)
        if mono.shape[0] > max_samples:
            mono = mono[:max_samples]

    return np.ascontiguousarray(mono, dtype=np.float32)


def _decode_audio_with_av(
    path: str | Path,
    target_sr: int,
    max_seconds: float | None,
) -> np.ndarray | None:
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError(f"max_seconds must be positive, got {max_seconds}.")
    max_samples = round(max_seconds * target_sr) if max_seconds is not None else None
    container = av.open(str(path))
    try:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
        chunks: list[np.ndarray] = []
        total_samples = 0
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                data = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                chunks.append(data)
                total_samples += data.shape[0]
            if max_samples is not None and total_samples >= max_samples:
                break
        if max_samples is None or total_samples < max_samples:
            for resampled in resampler.resample(None):
                data = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                chunks.append(data)
                total_samples += data.shape[0]
    finally:
        container.close()

    if not chunks:
        return np.zeros((0,), dtype=np.float32)

    mono = np.concatenate(chunks, axis=0)
    if max_samples is not None and mono.shape[0] > max_samples:
        mono = mono[:max_samples]
    return np.ascontiguousarray(mono, dtype=np.float32)


def load_audio_waveform(
    audio_source: str | Path | np.ndarray | dict[str, Any],
    target_sr: int = 48000,
    max_seconds: float = 10.0,
) -> np.ndarray:
    """Load, downmix to mono, resample to ``target_sr``, and crop to ``max_seconds``."""
    if isinstance(audio_source, dict):
        if "array" not in audio_source or "sampling_rate" not in audio_source:
            raise ValueError("Audio dict must contain 'array' and 'sampling_rate' keys.")
        return _resample_and_crop(
            np.asarray(audio_source["array"], dtype=np.float32),
            source_sr=int(audio_source["sampling_rate"]),
            target_sr=target_sr,
            max_seconds=max_seconds,
        )

    if isinstance(audio_source, np.ndarray):
        return _resample_and_crop(
            audio_source,
            source_sr=target_sr,
            target_sr=target_sr,
            max_seconds=max_seconds,
        )

    if isinstance(audio_source, (str, Path)):
        path = Path(audio_source)
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            return _resample_and_crop(
                mono,
                source_sr=int(sr),
                target_sr=target_sr,
                max_seconds=max_seconds,
            )
        except sf.LibsndfileError:
            decoded = _decode_audio_with_av(path, target_sr=target_sr, max_seconds=max_seconds)
            if decoded is None:
                raise ValueError(f"No audio stream found in {path}.")
            return decoded

    raise TypeError(
        f"Unsupported audio_source type {type(audio_source).__name__}; "
        "expected str, Path, np.ndarray, or dict."
    )


def _to_rgb_pil(frame: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, np.ndarray):
        if frame.ndim != 3:
            raise ValueError(f"Expected 3D image array [H, W, C], got shape {frame.shape}.")
        arr = frame
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Expected PIL.Image or np.ndarray frame, got {type(frame).__name__}.")


def _decode_video_frames_from_container(
    container: av.container.InputContainer,
    num_frames: int,
) -> list[Image.Image]:
    """Decode only the sampled frames instead of converting every frame to PIL RGB."""
    stream = container.streams.video[0]
    reported_frames = int(stream.frames) if stream.frames else 0

    if reported_frames > 0:
        target_indices = sample_frame_indices(reported_frames, num_frames)
        needed = set(target_indices)
        max_needed = max(needed)
        kept: dict[int, Image.Image] = {}
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in needed:
                kept[idx] = frame.to_image().convert("RGB")
            if idx >= max_needed:
                break
        if not kept:
            return []
        max_kept = max(kept)
        resolved: list[Image.Image] = []
        for target_idx in target_indices:
            if target_idx in kept:
                resolved.append(kept[target_idx])
            else:
                # Container header over-reported frame count; reuse the nearest decoded frame.
                fallback_idx = max((k for k in kept if k <= target_idx), default=max_kept)
                resolved.append(kept[fallback_idx])
        return resolved

    # Unknown frame count: bounded stride-doubling buffer avoids eager RAM blowup.
    cap = max(num_frames * 8, 128)
    stride = 1
    candidates: list[Image.Image] = []
    for idx, frame in enumerate(container.decode(video=0)):
        if idx % stride == 0:
            candidates.append(frame.to_image().convert("RGB"))
            if len(candidates) >= cap:
                candidates = candidates[::2]
                stride *= 2
    if not candidates:
        return []
    indices = sample_frame_indices(len(candidates), num_frames)
    return [candidates[i] for i in indices]


def load_video_frames(
    video_source: str | Path | list[Image.Image] | np.ndarray,
    num_frames: int = 8,
    extract_video_audio: bool = False,
    audio_sample_rate: int = 48000,
    max_audio_seconds: float = 10.0,
) -> tuple[list[Image.Image], np.ndarray | None]:
    """Load and uniformly sample ``num_frames`` RGB frames from a video source."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")

    if isinstance(video_source, (list, tuple)):
        if len(video_source) == 0:
            raise ValueError("video_source must contain at least 1 frame.")
        indices = sample_frame_indices(len(video_source), num_frames)
        return [_to_rgb_pil(video_source[i]) for i in indices], None

    if isinstance(video_source, np.ndarray):
        if video_source.ndim != 4 or video_source.shape[0] == 0:
            raise ValueError(
                f"Expected video array with shape [T, H, W, C] and T >= 1, got {video_source.shape}."
            )
        indices = sample_frame_indices(video_source.shape[0], num_frames)
        return [_to_rgb_pil(video_source[i]) for i in indices], None

    if isinstance(video_source, (str, Path)):
        path = Path(video_source)
        has_audio = False
        container = av.open(str(path))
        try:
            if not container.streams.video:
                raise ValueError(f"No video stream found in {path}.")
            has_audio = bool(container.streams.audio)
            sampled = _decode_video_frames_from_container(container, num_frames)
        finally:
            container.close()

        if not sampled:
            raise ValueError(f"video_source {path} must contain at least 1 decodable frame.")

        audio: np.ndarray | None = None
        if extract_video_audio and has_audio:
            audio = _decode_audio_with_av(
                path,
                target_sr=audio_sample_rate,
                max_seconds=max_audio_seconds,
            )
        return sampled, audio

    raise TypeError(
        f"Unsupported video_source type {type(video_source).__name__}; "
        "expected str, Path, list[Image.Image], or np.ndarray."
    )


class _StubTokenizer:
    """Deterministic byte-level tokenizer stub for fast CPU tests."""

    def __init__(self, max_length: int = 16, vocab_size: int = 32000) -> None:
        self.max_length = max_length
        self.vocab_size = vocab_size

    def __call__(
        self,
        text: str | Sequence[str],
        padding: str = "max_length",
        truncation: bool = True,
        max_length: int | None = None,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del padding, truncation, return_tensors
        texts = [text] if isinstance(text, str) else list(text)
        length = self.max_length if max_length is None else max_length
        input_ids = torch.zeros((len(texts), length), dtype=torch.long)
        attention_mask = torch.zeros((len(texts), length), dtype=torch.long)
        for row, item in enumerate(texts):
            encoded = item.encode("utf-8")[:length]
            for col, byte in enumerate(encoded):
                input_ids[row, col] = (byte % (self.vocab_size - 1)) + 1
                attention_mask[row, col] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class _StubImageProcessor:
    """Minimal image processor stub that resizes and normalizes RGB images."""

    def __init__(self, image_size: int = 32) -> None:
        self.image_size = image_size

    def __call__(
        self,
        images: Image.Image | Sequence[Image.Image],
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del return_tensors
        img_list = [images] if isinstance(images, Image.Image) else list(images)
        tensors: list[torch.Tensor] = []
        for img in img_list:
            resized = img.convert("RGB").resize((self.image_size, self.image_size))
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            arr = (arr - 0.5) / 0.5
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        return {"pixel_values": torch.stack(tensors, dim=0)}


class _StubAudioFeatureExtractor:
    """Minimal audio feature extractor stub outputting ``[B, 1, F, T]`` tensors."""

    def __init__(
        self,
        sample_rate: int = 48000,
        num_mels: int = 64,
        num_frames: int = 64,
        max_seconds: float = 10.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.num_mels = num_mels
        self.num_frames = num_frames
        self.max_seconds = max_seconds

    def __call__(
        self,
        raw_speech: np.ndarray | Sequence[np.ndarray],
        sampling_rate: int | None = None,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del return_tensors
        sr = self.sample_rate if sampling_rate is None else sampling_rate
        wav_list = [raw_speech] if isinstance(raw_speech, np.ndarray) else list(raw_speech)
        max_samples = round(self.max_seconds * sr)
        total_bins = self.num_mels * self.num_frames

        features: list[torch.Tensor] = []
        is_longer: list[bool] = []
        for wav in wav_list:
            arr = np.asarray(wav, dtype=np.float32).reshape(-1)
            is_longer.append(arr.shape[0] > max_samples)
            if arr.shape[0] == 0:
                spec = np.zeros((1, self.num_mels, self.num_frames), dtype=np.float32)
            else:
                idx = np.linspace(0, arr.shape[0] - 1, total_bins)
                sampled = np.interp(idx, np.arange(arr.shape[0]), arr).astype(np.float32)
                spec = sampled.reshape(1, self.num_mels, self.num_frames)
            features.append(torch.from_numpy(spec))

        return {
            "input_features": torch.stack(features, dim=0),
            "is_longer": torch.tensor(is_longer, dtype=torch.bool).unsqueeze(-1),
        }


class OmniEmbedProcessor:
    """Unified processor wrapping text tokenizer, image processor, and audio extractor."""

    _auto_class: str | None = None

    @classmethod
    def register_for_auto_class(cls, auto_class: str | type = "AutoProcessor") -> None:
        """Register this processor class for HuggingFace ``AutoProcessor`` loading."""
        if not isinstance(auto_class, str):
            auto_class = auto_class.__name__

        import transformers.models.auto as auto_module

        if not hasattr(auto_module, auto_class):
            raise ValueError(f"{auto_class} is not a valid auto class.")

        cls._auto_class = auto_class

    def __init__(
        self,
        tokenizer: Any = None,
        image_processor: Any = None,
        audio_feature_extractor: Any = None,
        *,
        image_size: int = 224,
        max_length: int = 64,
        audio_sample_rate: int = 48000,
        max_audio_seconds: float = 10.0,
        is_stub: bool = False,
        vision_text_backbone: str = DEFAULT_VISION_TEXT_BACKBONE,
        audio_backbone: str = DEFAULT_AUDIO_BACKBONE,
    ) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.audio_feature_extractor = audio_feature_extractor
        self.image_size = image_size
        self.max_length = max_length
        self.audio_sample_rate = audio_sample_rate
        self.max_audio_seconds = max_audio_seconds
        self.is_stub = is_stub
        self.vision_text_backbone = vision_text_backbone
        self.audio_backbone = audio_backbone

    @classmethod
    def create_stub(
        cls,
        image_size: int = 32,
        max_length: int = 16,
        sample_rate: int = 48000,
        max_audio_seconds: float = 10.0,
    ) -> OmniEmbedProcessor:
        """Create a lightweight stub processor suitable for fast CPU unit tests."""
        return cls(
            tokenizer=_StubTokenizer(max_length=max_length),
            image_processor=_StubImageProcessor(image_size=image_size),
            audio_feature_extractor=_StubAudioFeatureExtractor(
                sample_rate=sample_rate,
                max_seconds=max_audio_seconds,
            ),
            image_size=image_size,
            max_length=max_length,
            audio_sample_rate=sample_rate,
            max_audio_seconds=max_audio_seconds,
            is_stub=True,
        )

    def _normalize_video_batch(self, videos: Any) -> list[Any]:
        if isinstance(videos, (str, Path)):
            return [videos]
        if isinstance(videos, np.ndarray):
            if videos.ndim == 5:
                if videos.shape[0] == 0:
                    raise ValueError("videos batch must not be empty.")
                return [videos[i] for i in range(videos.shape[0])]
            if videos.ndim == 4:
                return [videos]
            raise ValueError(
                f"Expected video array with 4D [T, H, W, C] or 5D [B, T, H, W, C], "
                f"got shape {videos.shape}."
            )
        if isinstance(videos, (list, tuple)):
            if not videos:
                raise ValueError("videos batch must not be empty.")
            first = videos[0]
            if isinstance(first, Image.Image) or (
                isinstance(first, np.ndarray) and first.ndim == 3
            ):
                return [videos]
            return list(videos)
        raise TypeError(f"Unsupported videos input type: {type(videos).__name__}.")

    def __call__(
        self,
        text: str | Sequence[str] | None = None,
        images: Image.Image | np.ndarray | Sequence[Image.Image | np.ndarray] | None = None,
        videos: Any = None,
        audios: Any = None,
        num_frames: int = 8,
        extract_video_audio: bool = False,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        if return_tensors != "pt":
            raise ValueError(f"Unsupported return_tensors {return_tensors!r}; expected 'pt'.")
        if text is None and images is None and videos is None and audios is None:
            raise ValueError("At least one of text, images, videos, or audios must be provided.")

        outputs: dict[str, torch.Tensor] = {}

        if text is not None:
            if self.tokenizer is None:
                raise RuntimeError("No tokenizer configured on OmniEmbedProcessor.")
            texts = [text] if isinstance(text, str) else list(text)
            tok_out = self.tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            if isinstance(tok_out, Mapping):
                outputs["input_ids"] = tok_out["input_ids"]
                if "attention_mask" in tok_out:
                    outputs["attention_mask"] = tok_out["attention_mask"]

        if images is not None:
            if self.image_processor is None:
                raise RuntimeError("No image_processor configured on OmniEmbedProcessor.")
            if isinstance(images, (Image.Image, np.ndarray)):
                img_list = [_to_rgb_pil(images)]
            else:
                img_list = [_to_rgb_pil(img) for img in images]
            img_out = self.image_processor(images=img_list, return_tensors="pt")
            outputs["pixel_values"] = img_out["pixel_values"]

        if videos is not None:
            if self.image_processor is None:
                raise RuntimeError("No image_processor configured on OmniEmbedProcessor.")
            video_batch = self._normalize_video_batch(videos)
            all_frames: list[Image.Image] = []
            extracted_audios: list[np.ndarray | None] = []
            for video in video_batch:
                frames, audio = load_video_frames(
                    video,
                    num_frames=num_frames,
                    extract_video_audio=extract_video_audio,
                    audio_sample_rate=self.audio_sample_rate,
                    max_audio_seconds=self.max_audio_seconds,
                )
                all_frames.extend(frames)
                extracted_audios.append(audio)

            flat_pixels = self.image_processor(images=all_frames, return_tensors="pt")[
                "pixel_values"
            ]
            batch_size = len(video_batch)
            outputs["video_pixel_values"] = flat_pixels.reshape(
                batch_size, num_frames, *flat_pixels.shape[1:]
            )

            if extract_video_audio and any(a is not None and a.size > 0 for a in extracted_audios):
                if self.audio_feature_extractor is None:
                    raise RuntimeError(
                        "No audio_feature_extractor configured on OmniEmbedProcessor."
                    )
                wav_batch = [
                    np.zeros((self.audio_sample_rate,), dtype=np.float32)
                    if (a is None or a.size == 0)
                    else a
                    for a in extracted_audios
                ]
                aud_out = self.audio_feature_extractor(
                    wav_batch,
                    sampling_rate=self.audio_sample_rate,
                    return_tensors="pt",
                )
                outputs["audio_features"] = aud_out["input_features"]

        if audios is not None:
            if self.audio_feature_extractor is None:
                raise RuntimeError("No audio_feature_extractor configured on OmniEmbedProcessor.")
            if isinstance(audios, (str, Path, np.ndarray, dict)):
                audio_list = [audios]
            else:
                audio_list = list(audios)
            waveforms = [
                load_audio_waveform(
                    src,
                    target_sr=self.audio_sample_rate,
                    max_seconds=self.max_audio_seconds,
                )
                for src in audio_list
            ]
            for wav in waveforms:
                if wav.size == 0:
                    raise ValueError("Empty audio waveform")
            aud_out = self.audio_feature_extractor(
                waveforms,
                sampling_rate=self.audio_sample_rate,
                return_tensors="pt",
            )
            outputs["input_features"] = aud_out["input_features"]
            if "is_longer" in aud_out:
                outputs["is_longer"] = aud_out["is_longer"]

        return outputs

    def save_pretrained(self, save_directory: str | os.PathLike[str]) -> None:
        """Save processor configuration and underlying backend components."""
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "processor_class": self.__class__.__name__,
            "is_stub": self.is_stub,
            "image_size": self.image_size,
            "max_length": self.max_length,
            "audio_sample_rate": self.audio_sample_rate,
            "max_audio_seconds": self.max_audio_seconds,
            "vision_text_backbone": self.vision_text_backbone,
            "audio_backbone": self.audio_backbone,
        }
        (save_dir / PROCESSOR_CONFIG_FILENAME).write_text(
            json.dumps(config, indent=2),
            encoding="utf-8",
        )
        if not self.is_stub:
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(save_dir / "tokenizer")
            if self.image_processor is not None:
                self.image_processor.save_pretrained(save_dir / "image_processor")
            if self.audio_feature_extractor is not None:
                self.audio_feature_extractor.save_pretrained(save_dir / "audio_feature_extractor")

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str] | None = None,
        *,
        vision_text_backbone: str = DEFAULT_VISION_TEXT_BACKBONE,
        audio_backbone: str = DEFAULT_AUDIO_BACKBONE,
        image_size: int = 224,
        max_length: int = 64,
        audio_sample_rate: int = 48000,
        max_audio_seconds: float = 10.0,
        **kwargs: Any,
    ) -> OmniEmbedProcessor:
        """Load a saved OmniEmbedProcessor directory or build from HuggingFace backbones."""
        hub_kwargs = {k: kwargs[k] for k in _FORWARDED_HUB_KWARGS if k in kwargs}

        if pretrained_model_name_or_path is not None:
            path = Path(pretrained_model_name_or_path)
            cfg_path = path / PROCESSOR_CONFIG_FILENAME
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if cfg.get("is_stub"):
                    return cls.create_stub(
                        image_size=int(cfg["image_size"]),
                        max_length=int(cfg["max_length"]),
                        sample_rate=int(cfg["audio_sample_rate"]),
                        max_audio_seconds=float(cfg.get("max_audio_seconds", max_audio_seconds)),
                    )
                tokenizer = AutoTokenizer.from_pretrained(str(path / "tokenizer"), **hub_kwargs)
                image_processor = AutoImageProcessor.from_pretrained(
                    str(path / "image_processor"), **hub_kwargs
                )
                audio_feature_extractor = AutoFeatureExtractor.from_pretrained(
                    str(path / "audio_feature_extractor"), **hub_kwargs
                )
                return cls(
                    tokenizer=tokenizer,
                    image_processor=image_processor,
                    audio_feature_extractor=audio_feature_extractor,
                    image_size=int(cfg.get("image_size", image_size)),
                    max_length=int(cfg.get("max_length", max_length)),
                    audio_sample_rate=int(cfg.get("audio_sample_rate", audio_sample_rate)),
                    max_audio_seconds=float(cfg.get("max_audio_seconds", max_audio_seconds)),
                    is_stub=False,
                    vision_text_backbone=str(cfg.get("vision_text_backbone", vision_text_backbone)),
                    audio_backbone=str(cfg.get("audio_backbone", audio_backbone)),
                )
            if not path.exists():
                repo_id = str(pretrained_model_name_or_path)
                from huggingface_hub import hf_hub_download
                from huggingface_hub.errors import (
                    EntryNotFoundError,
                    HfHubHTTPError,
                    LocalEntryNotFoundError,
                    RepositoryNotFoundError,
                )

                try:
                    downloaded_cfg = hf_hub_download(
                        repo_id=repo_id,
                        filename=PROCESSOR_CONFIG_FILENAME,
                        **hub_kwargs,
                    )
                except (
                    EntryNotFoundError,
                    RepositoryNotFoundError,
                    LocalEntryNotFoundError,
                    HfHubHTTPError,
                    OSError,
                    ValueError,
                ):
                    downloaded_cfg = None
                if downloaded_cfg is not None:
                    cfg = json.loads(Path(downloaded_cfg).read_text(encoding="utf-8"))
                    if cfg.get("is_stub"):
                        return cls.create_stub(
                            image_size=int(cfg["image_size"]),
                            max_length=int(cfg["max_length"]),
                            sample_rate=int(cfg["audio_sample_rate"]),
                            max_audio_seconds=float(
                                cfg.get("max_audio_seconds", max_audio_seconds)
                            ),
                        )
                    tokenizer = AutoTokenizer.from_pretrained(
                        repo_id, subfolder="tokenizer", **hub_kwargs
                    )
                    image_processor = AutoImageProcessor.from_pretrained(
                        repo_id, subfolder="image_processor", **hub_kwargs
                    )
                    audio_feature_extractor = AutoFeatureExtractor.from_pretrained(
                        repo_id, subfolder="audio_feature_extractor", **hub_kwargs
                    )
                    return cls(
                        tokenizer=tokenizer,
                        image_processor=image_processor,
                        audio_feature_extractor=audio_feature_extractor,
                        image_size=int(cfg.get("image_size", image_size)),
                        max_length=int(cfg.get("max_length", max_length)),
                        audio_sample_rate=int(cfg.get("audio_sample_rate", audio_sample_rate)),
                        max_audio_seconds=float(cfg.get("max_audio_seconds", max_audio_seconds)),
                        is_stub=False,
                        vision_text_backbone=str(
                            cfg.get("vision_text_backbone", vision_text_backbone)
                        ),
                        audio_backbone=str(cfg.get("audio_backbone", audio_backbone)),
                    )
            vision_text_backbone = str(pretrained_model_name_or_path)

        tokenizer = AutoTokenizer.from_pretrained(vision_text_backbone, **hub_kwargs)
        image_processor = AutoImageProcessor.from_pretrained(vision_text_backbone, **hub_kwargs)
        audio_feature_extractor = AutoFeatureExtractor.from_pretrained(audio_backbone, **hub_kwargs)
        return cls(
            tokenizer=tokenizer,
            image_processor=image_processor,
            audio_feature_extractor=audio_feature_extractor,
            image_size=image_size,
            max_length=max_length,
            audio_sample_rate=audio_sample_rate,
            max_audio_seconds=max_audio_seconds,
            is_stub=False,
            vision_text_backbone=vision_text_backbone,
            audio_backbone=audio_backbone,
        )
