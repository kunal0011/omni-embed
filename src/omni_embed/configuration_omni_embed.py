"""Configuration class for the OmniEmbed 4-modality embedding model."""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig

from omni_embed.quantization import MATRYOSHKA_DIMS


class OmniEmbedConfig(PretrainedConfig):
    """Configuration for :class:`~omni_embed.modeling_omni_embed.OmniEmbedModel`."""

    model_type = "omni_embed"

    def __init__(
        self,
        vision_text_backbone: str = "google/siglip2-base-patch16-224",
        audio_backbone: str = "laion/clap-htsat-unfused",
        backbone_dim: int = 768,
        embed_dim: int = 1024,
        matryoshka_dims: list[int] | tuple[int, ...] | None = None,
        max_video_frames: int = 32,
        default_video_frames: int = 8,
        temporal_layers: int = 2,
        temporal_heads: int = 8,
        audio_sample_rate: int = 48000,
        default_audio_weight: float = 0.3,
        int8_ranges: list[list[float]] | None = None,
        init_from_pretrained: bool = True,
        use_tiny_test_backbones: bool = False,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault(
            "auto_map",
            {
                "AutoConfig": "configuration_omni_embed.OmniEmbedConfig",
                "AutoModel": "modeling_omni_embed.OmniEmbedModel",
                "AutoProcessor": "processing_omni_embed.OmniEmbedProcessor",
            },
        )
        super().__init__(**kwargs)
        self.vision_text_backbone = vision_text_backbone
        self.audio_backbone = audio_backbone
        self.backbone_dim = backbone_dim
        self.embed_dim = embed_dim
        self.matryoshka_dims = (
            list(MATRYOSHKA_DIMS) if matryoshka_dims is None else list(matryoshka_dims)
        )
        self.max_video_frames = max_video_frames
        self.default_video_frames = default_video_frames
        self.temporal_layers = temporal_layers
        self.temporal_heads = temporal_heads
        self.audio_sample_rate = audio_sample_rate
        self.default_audio_weight = default_audio_weight
        self.int8_ranges = int8_ranges
        self.init_from_pretrained = init_from_pretrained
        self.use_tiny_test_backbones = use_tiny_test_backbones
