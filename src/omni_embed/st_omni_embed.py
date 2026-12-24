"""Sentence-Transformers v5.4+ compatible wrapper module for OmniEmbed."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.modeling_omni_embed import OmniEmbedModel
from omni_embed.processing_omni_embed import OmniEmbedProcessor

try:
    from sentence_transformers.sentence_transformer.modules import InputModule
except ImportError:  # pragma: no cover - Sentence-Transformers v5.x compatibility
    from sentence_transformers.models import InputModule

_SUPPORTED_MODALITIES: tuple[str, ...] = ("text", "image", "video", "audio")


def _infer_modality_from_inputs(inputs: Any) -> str:
    """Infer modality from an input batch or single item."""
    if isinstance(inputs, str):
        return "text"
    if isinstance(inputs, Image.Image):
        return "image"
    if isinstance(inputs, np.ndarray):
        return "audio" if inputs.ndim == 1 else "image"
    if isinstance(inputs, Mapping):
        for key in ("text", "image", "video", "audio"):
            if key in inputs:
                return key
        raise ValueError(
            f"Cannot infer modality from dict keys {sorted(inputs.keys())}; "
            "expected one of: text, image, video, audio."
        )
    if isinstance(inputs, Sequence) and len(inputs) > 0:
        first = inputs[0]
        if isinstance(first, str):
            return "text"
        if isinstance(first, Image.Image):
            return "image"
        if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(
            first[0], (Image.Image, np.ndarray)
        ):
            return "video"
        if isinstance(first, np.ndarray):
            return "audio" if first.ndim == 1 else "image"
        if isinstance(first, Mapping):
            return _infer_modality_from_inputs(first)
    raise ValueError(f"Unable to infer modality from inputs of type {type(inputs).__name__}.")


def _infer_modality_from_features(features: Mapping[str, Any]) -> str:
    """Infer modality from tokenized/preprocessed feature keys."""
    if "modality" in features:
        modality = str(features["modality"])
        if modality not in _SUPPORTED_MODALITIES:
            raise ValueError(
                f"Unsupported modality {modality!r}; expected one of: {_SUPPORTED_MODALITIES}."
            )
        return modality
    if "video_pixel_values" in features:
        return "video"
    if "input_features" in features:
        return "audio"
    if "pixel_values" in features:
        return "image"
    if "input_ids" in features:
        return "text"
    raise ValueError(
        f"Cannot infer modality from feature keys {sorted(features.keys())}."
    )


class OmniEmbedSTModule(InputModule):
    """Custom SentenceTransformer module delegating to OmniEmbedModel and OmniEmbedProcessor."""

    save_in_root: bool = True

    def __init__(
        self,
        model_name_or_path: str | None = None,
        model: OmniEmbedModel | None = None,
        processor: OmniEmbedProcessor | None = None,
        trust_remote_code: bool = True,
        default_video_frames: int | None = None,
        token: bool | str | None = None,
        cache_dir: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        config_kwargs: Mapping[str, Any] | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        processor_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.trust_remote_code = trust_remote_code

        hub_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        if token is not None:
            hub_kwargs["token"] = token
        if cache_dir is not None:
            hub_kwargs["cache_dir"] = cache_dir
        if revision is not None:
            hub_kwargs["revision"] = revision

        if model is None:
            if model_name_or_path is None:
                raise ValueError("Provide either 'model_name_or_path' or an initialized 'model'.")
            resolved_cfg_kwargs = {**hub_kwargs, **(dict(config_kwargs) if config_kwargs else {})}
            resolved_model_kwargs = {**hub_kwargs, **(dict(model_kwargs) if model_kwargs else {})}
            cfg = OmniEmbedConfig.from_pretrained(model_name_or_path, **resolved_cfg_kwargs)
            model = OmniEmbedModel.from_pretrained(
                model_name_or_path,
                config=cfg,
                **resolved_model_kwargs,
            )
        self.model = model

        if processor is None and model_name_or_path is not None:
            processor_cfg = Path(model_name_or_path) / "omni_embed_processor_config.json"
            if processor_cfg.exists() or not Path(model_name_or_path).exists():
                resolved_proc_kwargs = {
                    **hub_kwargs,
                    **(dict(processor_kwargs) if processor_kwargs else {}),
                }
                processor = OmniEmbedProcessor.from_pretrained(
                    model_name_or_path,
                    **resolved_proc_kwargs,
                )
        self.processor = processor
        if self.processor is not None and self.processor.tokenizer is not None:
            self.tokenizer = self.processor.tokenizer

        self.default_video_frames = (
            int(default_video_frames)
            if default_video_frames is not None
            else int(self.model.config.default_video_frames)
        )

    @property
    def modalities(self) -> list[str]:
        return list(_SUPPORTED_MODALITIES)

    def get_sentence_embedding_dimension(self) -> int:
        return int(self.model.config.embed_dim)

    def _require_processor(self) -> OmniEmbedProcessor:
        if self.processor is None:
            raise RuntimeError(
                "OmniEmbedSTModule has no processor attached; pass 'processor=' or load from "
                "a directory containing omni_embed_processor_config.json."
            )
        return self.processor

    def preprocess(
        self,
        inputs: Any,
        prompt: str | None = None,
        modality: str | None = None,
        num_frames: int | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor | Any]:
        processor = self._require_processor()
        resolved_modality = modality or _infer_modality_from_inputs(inputs)

        if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes)):
            items = list(inputs)
            if items and isinstance(items[0], Mapping):
                items = [item[resolved_modality] for item in items]
        elif isinstance(inputs, Mapping):
            items = [inputs[resolved_modality]]
        else:
            items = [inputs]

        if resolved_modality == "text":
            texts = [str(item) for item in items]
            if prompt:
                texts = self._prepend_prompt(texts, prompt)
            features: dict[str, Any] = processor(text=texts, return_tensors="pt")
        elif resolved_modality == "image":
            features = processor(images=items, return_tensors="pt")
        elif resolved_modality == "video":
            frames = self.default_video_frames if num_frames is None else int(num_frames)
            features = processor(videos=items, num_frames=frames, return_tensors="pt")
        elif resolved_modality == "audio":
            features = processor(audios=items, return_tensors="pt")
        else:
            raise ValueError(
                f"Unsupported modality {resolved_modality!r}; "
                f"expected one of: {_SUPPORTED_MODALITIES}."
            )

        features["modality"] = resolved_modality
        return features

    def tokenize(self, texts: list[str], **kwargs: Any) -> dict[str, torch.Tensor | Any]:
        return self.preprocess(texts, **kwargs)

    def forward(self, features: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        modality = _infer_modality_from_features(features)
        if modality == "text":
            emb = self.model.encode_text(
                input_ids=features["input_ids"],
                attention_mask=features.get("attention_mask"),
            )
        elif modality == "image":
            emb = self.model.encode_image(pixel_values=features["pixel_values"])
        elif modality == "video":
            emb = self.model.encode_video(
                video_pixel_values=features["video_pixel_values"],
                audio_features=features.get("audio_features"),
                fuse_audio=bool(kwargs.get("fuse_audio", False)),
                audio_weight=kwargs.get("audio_weight"),
            )
        elif modality == "audio":
            emb = self.model.encode_audio(
                input_features=features["input_features"],
                is_longer=features.get("is_longer"),
            )
        else:  # pragma: no cover - guarded by _infer_modality_from_features
            raise ValueError(f"Unsupported modality {modality!r}.")

        out = dict(features)
        out["sentence_embedding"] = emb
        return out

    def save(self, output_path: str, *args: Any, safe_serialization: bool = True, **kwargs: Any) -> None:
        out_dir = Path(output_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir, safe_serialization=safe_serialization)
        if self.processor is not None:
            self.processor.save_pretrained(out_dir)

    @classmethod
    def load(
        cls,
        model_name_or_path: str,
        subfolder: str = "",
        token: bool | str | None = None,
        cache_folder: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        trust_remote_code: bool = True,
        processor: OmniEmbedProcessor | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        processor_kwargs: Mapping[str, Any] | None = None,
        config_kwargs: Mapping[str, Any] | None = None,
        backend: str | None = None,
        init_defaults: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> OmniEmbedSTModule:
        del backend, init_defaults, kwargs
        path = str(Path(model_name_or_path) / subfolder) if subfolder else model_name_or_path
        hub_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        if token is not None:
            hub_kwargs["token"] = token
        if cache_folder is not None:
            hub_kwargs["cache_dir"] = cache_folder
        if revision is not None:
            hub_kwargs["revision"] = revision

        resolved_cfg_kwargs = {**hub_kwargs, **(dict(config_kwargs) if config_kwargs else {})}
        resolved_model_kwargs = {**hub_kwargs, **(dict(model_kwargs) if model_kwargs else {})}
        resolved_proc_kwargs = {**hub_kwargs, **(dict(processor_kwargs) if processor_kwargs else {})}

        cfg = OmniEmbedConfig.from_pretrained(path, **resolved_cfg_kwargs)
        model = OmniEmbedModel.from_pretrained(path, config=cfg, **resolved_model_kwargs)
        return cls(
            model_name_or_path=path,
            model=model,
            processor=processor,
            trust_remote_code=trust_remote_code,
            token=token,
            cache_dir=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
            processor_kwargs=resolved_proc_kwargs,
        )
