"""Four-modality (text, image, video, audio) OmniEmbed model architecture."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from transformers import (
    ClapAudioConfig,
    ClapAudioModel,
    ClapModel,
    PreTrainedModel,
    SiglipConfig,
    SiglipModel,
    SiglipTextConfig,
    SiglipTextModel,
    SiglipVisionConfig,
    SiglipVisionModel,
)
from transformers.modeling_outputs import BaseModelOutputWithPooling

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.quantization import MATRYOSHKA_DIMS, quantize_embeddings


class ModalityProjectionHead(nn.Module):
    """Two-layer GELU projection head with LayerNorm and a linear skip connection."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class TemporalVideoAdapter(nn.Module):
    """Temporal Transformer adapter with zero-gated residual over mean pooling."""

    def __init__(
        self,
        hidden_dim: int,
        max_frames: int = 32,
        num_layers: int = 2,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_frames = max_frames
        self.pos_embed = nn.Parameter(torch.zeros(1, max_frames, hidden_dim))
        nn.init.normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.attn_pool = nn.Linear(hidden_dim, 1)
        self.gate = nn.Parameter(torch.zeros(1))

    def _subsample(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        if t == 0:
            raise ValueError("Video sequence must contain at least 1 frame.")
        if t > self.max_frames:
            indices = torch.linspace(0, t - 1, steps=self.max_frames, device=x.device).long()
            return x[:, indices]
        return x

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        x = self._subsample(frame_features)
        t = x.shape[1]
        mean_pool = x.mean(dim=1)
        encoded = self.encoder(x + self.pos_embed[:, :t, :])
        attn_weights = torch.softmax(self.attn_pool(encoded).squeeze(-1), dim=-1).unsqueeze(-1)
        attn_pool = (encoded * attn_weights).sum(dim=1)
        return mean_pool + self.gate * attn_pool


class _TinyAttentionBlock(nn.Module):
    """Lightweight self-attention block exposing q/k/v/out_proj for LoRA tests."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        attn = F.scaled_dot_product_attention(self.q_proj(h), self.k_proj(h), self.v_proj(h))
        return x + self.out_proj(attn)


class _TinyTextEncoder(nn.Module):
    def __init__(self, hidden_dim: int, vocab_size: int = 32000) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.block = _TinyAttentionBlock(hidden_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> BaseModelOutputWithPooling:
        h = self.block(self.embedding(input_ids))
        if attention_mask is not None:
            mask = attention_mask.to(dtype=h.dtype).unsqueeze(-1)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        else:
            pooled = h.mean(dim=1)
        return BaseModelOutputWithPooling(last_hidden_state=h, pooler_output=pooled)


class _TinyVisionEncoder(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, hidden_dim, kernel_size=4, stride=4)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.block = _TinyAttentionBlock(hidden_dim)

    def forward(self, pixel_values: torch.Tensor) -> BaseModelOutputWithPooling:
        tokens = self.pool(self.patch(pixel_values)).flatten(2).transpose(1, 2)
        h = self.block(tokens)
        return BaseModelOutputWithPooling(last_hidden_state=h, pooler_output=h.mean(dim=1))


class _TinyAudioEncoder(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.patch = nn.Conv2d(1, hidden_dim, kernel_size=4, stride=4)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.block = _TinyAttentionBlock(hidden_dim)

    def forward(
        self,
        input_features: torch.Tensor,
        is_longer: torch.Tensor | None = None,
    ) -> BaseModelOutputWithPooling:
        del is_longer
        x = input_features
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)
        tokens = self.pool(self.patch(x)).flatten(2).transpose(1, 2)
        h = self.block(tokens)
        return BaseModelOutputWithPooling(last_hidden_state=h, pooler_output=h.mean(dim=1))


class OmniEmbedModel(PreTrainedModel):
    """Unified 4-modality Matryoshka embedding model (text, image, video, audio)."""

    config_class = OmniEmbedConfig
    main_input_name = "input_ids"
    _lora_target_modules = ("q_proj", "k_proj", "v_proj", "out_proj")

    def __init__(self, config: OmniEmbedConfig) -> None:
        super().__init__(config)
        self.config = config
        self._build_backbones(config)

        backbone_dim = config.backbone_dim
        embed_dim = config.embed_dim
        self.video_adapter = TemporalVideoAdapter(
            hidden_dim=backbone_dim,
            max_frames=config.max_video_frames,
            num_layers=config.temporal_layers,
            num_heads=config.temporal_heads,
        )
        self.text_proj = ModalityProjectionHead(backbone_dim, embed_dim)
        self.vision_proj = ModalityProjectionHead(backbone_dim, embed_dim)
        self.audio_proj = ModalityProjectionHead(backbone_dim, embed_dim)

        self.post_init()

    def _build_backbones(self, config: OmniEmbedConfig) -> None:
        if config.use_tiny_test_backbones:
            self.text_encoder: nn.Module = _TinyTextEncoder(config.backbone_dim)
            self.vision_encoder: nn.Module = _TinyVisionEncoder(config.backbone_dim)
            self.audio_encoder: nn.Module = _TinyAudioEncoder(config.backbone_dim)
            return

        if config.init_from_pretrained:
            siglip = SiglipModel.from_pretrained(config.vision_text_backbone)
            self.text_encoder = siglip.text_model
            self.vision_encoder = siglip.vision_model
            clap = ClapModel.from_pretrained(config.audio_backbone)
            self.audio_encoder = clap.audio_model
            # Persist sub-backbone architectures so reloaded checkpoints do not re-download.
            config.text_config = self.text_encoder.config.to_dict()
            config.vision_config = self.vision_encoder.config.to_dict()
            config.audio_config = self.audio_encoder.config.to_dict()
            return

        text_cfg_dict = getattr(config, "text_config", None)
        vision_cfg_dict = getattr(config, "vision_config", None)
        audio_cfg_dict = getattr(config, "audio_config", None)

        if text_cfg_dict is not None:
            text_cfg = SiglipTextConfig.from_dict(text_cfg_dict)
        else:
            text_cfg = SiglipConfig().text_config
        if vision_cfg_dict is not None:
            vision_cfg = SiglipVisionConfig.from_dict(vision_cfg_dict)
        else:
            vision_cfg = SiglipConfig().vision_config
        if audio_cfg_dict is not None:
            audio_cfg = ClapAudioConfig.from_dict(audio_cfg_dict)
        else:
            audio_cfg = ClapAudioConfig()

        self.text_encoder = SiglipTextModel(text_cfg)
        self.vision_encoder = SiglipVisionModel(vision_cfg)
        self.audio_encoder = ClapAudioModel(audio_cfg)

    def _init_weights(self, module: nn.Module) -> None:
        # Backbones and custom heads already manage their own initialization; preserve
        # pretrained weights and TemporalVideoAdapter's zero-initialized gate.
        return None

    def _encode_vision_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.vision_encoder(pixel_values=pixel_values)
        return outputs.pooler_output

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        return F.normalize(self.text_proj(outputs.pooler_output), p=2, dim=-1)

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self._encode_vision_features(pixel_values)
        return F.normalize(self.vision_proj(features), p=2, dim=-1)

    def encode_audio(
        self,
        input_features: torch.Tensor,
        is_longer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.audio_encoder(input_features=input_features, is_longer=is_longer)
        return F.normalize(self.audio_proj(outputs.pooler_output), p=2, dim=-1)

    def encode_video(
        self,
        video_pixel_values: torch.Tensor,
        audio_features: torch.Tensor | None = None,
        fuse_audio: bool = False,
        audio_weight: float | None = None,
    ) -> torch.Tensor:
        b, t = video_pixel_values.shape[:2]
        if t == 0:
            raise ValueError("video_pixel_values must contain at least 1 frame.")
        if t > self.config.max_video_frames:
            indices = torch.linspace(
                0, t - 1, steps=self.config.max_video_frames, device=video_pixel_values.device
            ).long()
            video_pixel_values = video_pixel_values[:, indices]
            t = self.config.max_video_frames

        flat_frames = video_pixel_values.reshape(b * t, *video_pixel_values.shape[2:])
        frame_features = self._encode_vision_features(flat_frames).reshape(b, t, -1)
        pooled_video = self.video_adapter(frame_features)
        video_emb = F.normalize(self.vision_proj(pooled_video), p=2, dim=-1)

        if fuse_audio and audio_features is not None:
            weight = (
                self.config.default_audio_weight if audio_weight is None else float(audio_weight)
            )
            if not (0.0 <= weight <= 1.0):
                raise ValueError(f"audio_weight must be in [0, 1], got {weight}.")
            audio_emb = self.encode_audio(audio_features)
            video_emb = F.normalize((1.0 - weight) * video_emb + weight * audio_emb, p=2, dim=-1)
        return video_emb

    @torch.no_grad()
    def encode(
        self,
        modality: str,
        inputs: dict[str, torch.Tensor],
        dim: int = 1024,
        precision: str = "float32",
        fuse_audio: bool = False,
        audio_weight: float | None = None,
    ) -> np.ndarray | torch.Tensor:
        if modality == "text":
            emb = self.encode_text(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
        elif modality == "image":
            emb = self.encode_image(pixel_values=inputs["pixel_values"])
        elif modality == "video":
            emb = self.encode_video(
                video_pixel_values=inputs["video_pixel_values"],
                audio_features=inputs.get("audio_features"),
                fuse_audio=fuse_audio,
                audio_weight=audio_weight,
            )
        elif modality == "audio":
            emb = self.encode_audio(
                input_features=inputs["input_features"],
                is_longer=inputs.get("is_longer"),
            )
        else:
            raise ValueError(
                f"Unsupported modality {modality!r}; expected one of: text, image, video, audio."
            )

        int8_ranges = (
            None
            if self.config.int8_ranges is None
            else np.asarray(self.config.int8_ranges, dtype=np.float32)
        )
        allowed_dims = tuple(self.config.matryoshka_dims or MATRYOSHKA_DIMS)
        return quantize_embeddings(
            emb,
            dim=dim,
            precision=precision,
            int8_ranges=int8_ranges,
            allowed_dims=allowed_dims,
        )

    def freeze_anchor(self) -> None:
        """Stage 1: freeze SigLIP text/vision backbones, keep adapters/projections/audio trainable."""
        for module in (self.text_encoder, self.vision_encoder):
            for param in module.parameters():
                param.requires_grad = False
        for module in (
            self.text_proj,
            self.vision_proj,
            self.video_adapter,
            self.audio_encoder,
            self.audio_proj,
        ):
            for param in module.parameters():
                param.requires_grad = True

    def apply_stage2_lora(
        self,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ) -> None:
        """Stage 2: attach LoRA adapters to SigLIP 2 text and vision encoder attention projections.

        The compact ~31M CLAP HTSAT ``audio_encoder`` remains fully trainable instead of
        receiving LoRA adapters.
        """
        if not isinstance(self.text_encoder, PeftModel):
            text_lora_config = LoraConfig(
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=list(self._lora_target_modules),
                bias="none",
            )
            self.text_encoder = get_peft_model(self.text_encoder, text_lora_config)
        if not isinstance(self.vision_encoder, PeftModel):
            # Exclude SiglipVisionModel.head.attention.out_proj: nn.MultiheadAttention reads
            # .weight directly and bypasses the wrapped module forward(), producing dead LoRA
            # weights and pre/post-merge divergence.
            vision_lora_config = LoraConfig(
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=list(self._lora_target_modules),
                exclude_modules=["head.attention.out_proj"],
                bias="none",
            )
            self.vision_encoder = get_peft_model(self.vision_encoder, vision_lora_config)

    def merge_and_unload_lora(self) -> None:
        """Merge Stage 2 LoRA adapters back into the text and vision encoders."""
        if isinstance(self.text_encoder, PeftModel):
            self.text_encoder = self.text_encoder.merge_and_unload()
        if isinstance(self.vision_encoder, PeftModel):
            self.vision_encoder = self.vision_encoder.merge_and_unload()

    def save_pretrained(
        self,
        save_directory: str | os.PathLike[str],
        **kwargs: Any,
    ) -> None:
        # Ensure saved checkpoints reload from local safetensors instead of re-downloading.
        orig_init = self.config.init_from_pretrained
        self.config.init_from_pretrained = False
        try:
            super().save_pretrained(save_directory, **kwargs)
        finally:
            self.config.init_from_pretrained = orig_init
