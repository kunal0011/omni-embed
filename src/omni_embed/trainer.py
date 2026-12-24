"""Two-stage OmniEmbed trainer with LoRA, Binary QAT, GradCache, and atomic checkpointing."""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import logging
import math
import os
import re
import shutil
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from peft import PeftModel
from torch import nn

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.data import VALID_MODALITIES, build_streaming_dataloader
from omni_embed.gradcache import GradCacheStep
from omni_embed.losses import AnchorDistillationLoss, MatryoshkaBinarySigLIPLoss
from omni_embed.modeling_omni_embed import OmniEmbedModel
from omni_embed.processing_omni_embed import (
    PROCESSOR_CONFIG_FILENAME,
    OmniEmbedProcessor,
)
from omni_embed.quantization import MATRYOSHKA_DIMS

logger = logging.getLogger(__name__)

_STEP_DIR_RE = re.compile(r"^step_(\d+)$")
_CHECKPOINT_FILENAME = "trainer_state.pt"


@dataclass
class TrainConfig:
    """Configuration for two-stage OmniEmbed training."""

    stage: int = 1
    max_steps: int = 100
    lr: float = 1e-4
    warmup_steps: int = 10
    weight_decay: float = 0.01
    precision: str = "bf16"
    chunk_size: int = 64
    virtual_batch_size: int = 1024
    video_batch_size: int | None = None
    log_every_steps: int = 1
    binary_weight: float = 0.0
    ste_beta_start: float = 1.0
    ste_beta_end: float = 10.0
    distill_weight: float = 0.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_grad_norm: float = 1.0
    checkpoint_dir: str = "checkpoints"
    save_every_steps: int = 500
    hf_checkpoint_repo: str | None = None
    # Optional fields used by the `omni-embed-train` CLI entrypoint.
    datasets_config: str = "configs/datasets.yaml"
    init_checkpoint: str | None = None
    vision_text_backbone: str | None = None
    audio_backbone: str | None = None
    use_tiny_test_backbones: bool = False
    backbone_dim: int | None = None
    embed_dim: int = 1024
    num_video_frames: int = 8
    seed: int = 42

    def __post_init__(self) -> None:
        if self.stage not in (1, 2):
            raise ValueError(f"stage must be 1 or 2, got {self.stage}.")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError(f"precision must be 'bf16' or 'fp32', got {self.precision!r}.")
        if self.max_steps < 0:
            raise ValueError(f"max_steps must be non-negative, got {self.max_steps}.")
        if self.lr < 0.0:
            raise ValueError(f"lr must be non-negative, got {self.lr}.")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {self.warmup_steps}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}.")
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}.")
        if self.virtual_batch_size <= 0:
            raise ValueError(
                f"virtual_batch_size must be positive, got {self.virtual_batch_size}."
            )
        if self.video_batch_size is not None and self.video_batch_size <= 0:
            raise ValueError(
                f"video_batch_size must be positive, got {self.video_batch_size}."
            )
        if self.log_every_steps <= 0:
            raise ValueError(
                f"log_every_steps must be positive, got {self.log_every_steps}."
            )
        if self.binary_weight < 0.0:
            raise ValueError(f"binary_weight must be non-negative, got {self.binary_weight}.")
        if self.ste_beta_start <= 0.0:
            raise ValueError(f"ste_beta_start must be positive, got {self.ste_beta_start}.")
        if self.ste_beta_end <= 0.0:
            raise ValueError(f"ste_beta_end must be positive, got {self.ste_beta_end}.")
        if self.distill_weight < 0.0:
            raise ValueError(f"distill_weight must be non-negative, got {self.distill_weight}.")
        if self.lora_r <= 0:
            raise ValueError(f"lora_r must be positive, got {self.lora_r}.")
        if self.lora_alpha <= 0:
            raise ValueError(f"lora_alpha must be positive, got {self.lora_alpha}.")
        if not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError(f"lora_dropout must be in [0, 1), got {self.lora_dropout}.")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be positive, got {self.max_grad_norm}.")
        if self.save_every_steps <= 0:
            raise ValueError(f"save_every_steps must be positive, got {self.save_every_steps}.")
        if self.num_video_frames <= 0:
            raise ValueError(f"num_video_frames must be positive, got {self.num_video_frames}.")
        if self.hf_checkpoint_repo == "":
            self.hf_checkpoint_repo = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        """Load and validate a :class:`TrainConfig` from a YAML file."""
        yaml_path = Path(path)
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}.")
        valid_keys = {f.name for f in fields(cls)}
        unknown = sorted(set(raw.keys()) - valid_keys)
        if unknown:
            raise ValueError(f"Unknown config key(s) in {yaml_path}: {', '.join(unknown)}.")
        return cls(**dict(raw))


class _AnchorTeacher(nn.Module):
    """Frozen snapshot of Stage 1 text encoder + projection head for distillation."""

    def __init__(self, text_encoder: nn.Module, text_proj: nn.Module) -> None:
        super().__init__()
        self.text_encoder = copy.deepcopy(text_encoder)
        self.text_proj = copy.deepcopy(text_proj)
        self.eval()
        for param in self.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        return F.normalize(self.text_proj(outputs.pooler_output), p=2, dim=-1)


def _move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=(device.type == "cuda"))
        else:
            moved[key] = value
    return moved


def _build_param_groups(
    model: nn.Module,
    loss_fn: nn.Module,
    weight_decay: float,
) -> list[dict[str, Any]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()

    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)

    for param in loss_fn.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        no_decay.append(param)

    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _atomic_write_torch_state(path: Path, state: dict[str, Any]) -> None:
    with path.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())


def _atomic_replace_dir(tmp_dir: Path, target_dir: Path) -> None:
    if target_dir.exists():
        backup_dir = target_dir.with_name(f"{target_dir.name}.bak")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        os.replace(target_dir, backup_dir)
        try:
            os.replace(tmp_dir, target_dir)
        except Exception:
            os.replace(backup_dir, target_dir)
            raise
        shutil.rmtree(backup_dir)
    else:
        os.replace(tmp_dir, target_dir)


def _find_latest_checkpoint_state(ckpt_root: Path) -> tuple[int, Path] | None:
    if not ckpt_root.exists() or not ckpt_root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for entry in ckpt_root.iterdir():
        if not entry.is_dir():
            continue
        match = _STEP_DIR_RE.match(entry.name)
        if not match:
            continue
        state_path = entry / _CHECKPOINT_FILENAME
        if state_path.is_file():
            candidates.append((int(match.group(1)), state_path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0]


def _resolve_trainer_state_path(path: Path) -> Path | None:
    if path.is_file():
        return path
    if path.is_dir():
        direct = path / _CHECKPOINT_FILENAME
        if direct.is_file():
            return direct
        latest = _find_latest_checkpoint_state(path)
        if latest is not None:
            return latest[1]
    return None


class OmniEmbedTrainer:
    """Two-stage trainer supporting GradCache, LoRA, Binary QAT, and atomic checkpoints."""

    def __init__(
        self,
        model: OmniEmbedModel,
        config: TrainConfig,
        batcher: Iterable[tuple[str, dict[str, Any], dict[str, Any]]],
        anchor_teacher: nn.Module | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.batcher = batcher
        self.device = next(self.model.parameters()).device
        self.global_step = 0

        self.anchor_teacher: nn.Module | None = None
        self.distill_loss_fn: AnchorDistillationLoss | None = None

        if config.stage == 1:
            self.model.freeze_anchor()
        else:
            # Snapshot frozen anchor teacher BEFORE attaching LoRA to text_encoder.
            if config.distill_weight > 0.0:
                if anchor_teacher is not None:
                    self.anchor_teacher = anchor_teacher.to(self.device)
                    self.anchor_teacher.eval()
                    for param in self.anchor_teacher.parameters():
                        param.requires_grad = False
                else:
                    self.anchor_teacher = _AnchorTeacher(
                        text_encoder=self.model.text_encoder,
                        text_proj=self.model.text_proj,
                    ).to(self.device)
                self.distill_loss_fn = AnchorDistillationLoss(weight=config.distill_weight).to(
                    self.device
                )

            self.model.apply_stage2_lora(
                r=config.lora_r,
                alpha=config.lora_alpha,
                dropout=config.lora_dropout,
            )

        matryoshka_dims = tuple(getattr(self.model.config, "matryoshka_dims", None) or MATRYOSHKA_DIMS)
        init_beta = self.compute_ste_beta(0)
        self.loss_fn = MatryoshkaBinarySigLIPLoss(
            matryoshka_dims=matryoshka_dims,
            binary_weight=config.binary_weight,
            ste_beta=init_beta,
        ).to(self.device)

        self.gradcache = GradCacheStep(loss_fn=self.loss_fn, chunk_size=config.chunk_size)

        param_groups = _build_param_groups(self.model, self.loss_fn, config.weight_decay)
        if not param_groups:
            raise RuntimeError("No trainable parameters found for optimizer.")
        self._trainable_params = [p for group in param_groups for p in group["params"]]
        self.optimizer = torch.optim.AdamW(param_groups, lr=config.lr)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=self._lr_lambda,
        )

    def _lr_lambda(self, current_step: int) -> float:
        max_steps = self.config.max_steps
        warmup_steps = self.config.warmup_steps
        if max_steps <= 0:
            return 0.0
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        if current_step >= max_steps:
            return 0.0
        progress = float(current_step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    def compute_ste_beta(self, step: int) -> float | None:
        """Compute Stage 2 STE sharpness beta (linear anneal first half, hard STE second half)."""
        if self.config.stage != 2 or self.config.binary_weight <= 0.0:
            return None
        half_steps = max(1, self.config.max_steps // 2)
        if step >= half_steps:
            return None
        if half_steps == 1:
            return float(self.config.ste_beta_start)
        progress = min(max(step / float(half_steps - 1), 0.0), 1.0)
        return float(
            self.config.ste_beta_start
            + progress * (self.config.ste_beta_end - self.config.ste_beta_start)
        )

    def _make_encode_fn(self, modality: str):
        if modality == "text":
            return lambda b: self.model.encode_text(
                input_ids=b["input_ids"],
                attention_mask=b.get("attention_mask"),
            )
        if modality == "image":
            return lambda b: self.model.encode_image(pixel_values=b["pixel_values"])
        if modality == "video":
            return lambda b: self.model.encode_video(
                video_pixel_values=b["video_pixel_values"],
                audio_features=b.get("audio_features"),
            )
        if modality == "audio":
            return lambda b: self.model.encode_audio(
                input_features=b["input_features"],
                is_longer=b.get("is_longer"),
            )
        raise ValueError(
            f"Unsupported modality {modality!r}; expected one of: {', '.join(VALID_MODALITIES)}."
        )

    def _encode_teacher(self, batch: Mapping[str, Any]) -> torch.Tensor:
        assert self.anchor_teacher is not None
        if hasattr(self.anchor_teacher, "encode_text"):
            return self.anchor_teacher.encode_text(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
            )
        return self.anchor_teacher(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
        )

    def _make_distill_anchor_fn(self):
        if self.anchor_teacher is None or self.distill_loss_fn is None:
            return None

        def _distill_fn(v_chunk: torch.Tensor, chunk_b: dict[str, Any]) -> torch.Tensor:
            with torch.no_grad():
                z_teacher = self._encode_teacher(chunk_b)
            return self.distill_loss_fn(v_chunk, z_teacher)

        return _distill_fn

    def _autocast_context(self):
        if self.config.precision == "bf16" and self.device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def save_checkpoint(self, step: int) -> Path:
        """Atomically save trainer state to ``step_XXXXXXXX/trainer_state.pt``."""
        ckpt_root = Path(self.config.checkpoint_dir)
        ckpt_root.mkdir(parents=True, exist_ok=True)
        target_dir = ckpt_root / f"step_{step:08d}"
        tmp_dir = ckpt_root / f"step_{step:08d}.tmp"

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        model_config = self.model.config.to_dict()
        model_config["init_from_pretrained"] = False

        state: dict[str, Any] = {
            "model_state_dict": self.model.state_dict(),
            "model_config": model_config,
            "loss_state_dict": self.loss_fn.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": int(step),
            "stage": int(self.config.stage),
            "config": self.config.to_dict(),
        }
        if self.anchor_teacher is not None:
            state["anchor_teacher_state_dict"] = self.anchor_teacher.state_dict()

        _atomic_write_torch_state(tmp_dir / _CHECKPOINT_FILENAME, state)
        _atomic_replace_dir(tmp_dir, target_dir)

        if self.config.hf_checkpoint_repo:
            try:
                from huggingface_hub import HfApi

                api = HfApi()
                api.upload_folder(
                    folder_path=str(target_dir),
                    repo_id=self.config.hf_checkpoint_repo,
                    path_in_repo=target_dir.name,
                    repo_type="model",
                )
            except Exception as exc:  # noqa: BLE001 — keep local atomic checkpoint intact on upload error
                logger.warning(
                    "Failed to upload checkpoint %s to %s: %s: %s",
                    target_dir,
                    self.config.hf_checkpoint_repo,
                    type(exc).__name__,
                    exc,
                )

        return target_dir

    def save_final_model(
        self,
        output_dir: str | Path | None = None,
        *,
        merge_lora: bool = True,
        in_place: bool = False,
        processor: Any | None = None,
    ) -> Path:
        """Atomically export a clean HuggingFace ``save_pretrained`` model directory."""
        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path(self.config.checkpoint_dir) / "final_model"
        )
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = target_dir.with_name(f"{target_dir.name}.tmp")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        has_lora = isinstance(self.model.text_encoder, PeftModel) or isinstance(
            self.model.vision_encoder, PeftModel
        )
        if merge_lora and has_lora:
            if in_place:
                self.model.merge_and_unload_lora()
                model_to_save = self.model
            else:
                model_to_save = copy.deepcopy(self.model)
                model_to_save.merge_and_unload_lora()
        else:
            model_to_save = self.model

        model_to_save.save_pretrained(str(tmp_dir))
        if processor is not None:
            processor.save_pretrained(str(tmp_dir))
        _atomic_replace_dir(tmp_dir, target_dir)
        return target_dir

    def load_latest_checkpoint(self) -> int:
        """Load the latest valid ``step_XXXXXXXX`` checkpoint if present; return its step."""
        latest = _find_latest_checkpoint_state(Path(self.config.checkpoint_dir))
        if latest is None:
            return 0

        _, state_path = latest
        state = torch.load(state_path, map_location=self.device, weights_only=False)

        saved_stage = int(state.get("stage", self.config.stage))
        if saved_stage != self.config.stage:
            raise ValueError(
                f"Checkpoint {state_path} is from stage {saved_stage}, "
                f"but trainer is configured for stage {self.config.stage}."
            )

        self.model.load_state_dict(state["model_state_dict"])
        self.loss_fn.load_state_dict(state["loss_state_dict"])
        if self.anchor_teacher is not None and "anchor_teacher_state_dict" in state:
            self.anchor_teacher.load_state_dict(state["anchor_teacher_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.global_step = int(state["global_step"])
        return self.global_step

    def train(self) -> dict[str, Any]:
        """Run the training loop until ``config.max_steps`` or batcher exhaustion."""
        self.model.train()
        if self.anchor_teacher is not None:
            self.anchor_teacher.eval()

        start_step = self.global_step
        losses: list[float] = []
        last_metrics: dict[str, float] = {}
        last_ste_beta: float | None = self.loss_fn.ste_beta
        modality_counts: dict[str, int] = {}

        batch_iter: Iterator[tuple[str, dict[str, Any], dict[str, Any]]] = iter(self.batcher)
        encode_text_fn = self._make_encode_fn("text")
        distill_anchor_fn = self._make_distill_anchor_fn()

        while self.global_step < self.config.max_steps:
            step_t0 = time.perf_counter()
            try:
                modality, media_batch, text_batch = next(batch_iter)
            except StopIteration:
                logger.info("Batcher exhausted at step %d.", self.global_step)
                break

            ste_beta = self.compute_ste_beta(self.global_step)
            self.loss_fn.ste_beta = ste_beta
            last_ste_beta = ste_beta

            media_batch = _move_batch_to_device(media_batch, self.device)
            text_batch = _move_batch_to_device(text_batch, self.device)
            encode_media_fn = self._make_encode_fn(modality)

            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast_context():
                loss_val, step_metrics = self.gradcache.step(
                    encode_a_fn=encode_media_fn,
                    encode_b_fn=encode_text_fn,
                    batch_a=media_batch,
                    batch_b=text_batch,
                    distill_anchor_fn=distill_anchor_fn,
                )

            torch.nn.utils.clip_grad_norm_(self._trainable_params, self.config.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()

            self.global_step += 1
            losses.append(float(loss_val))
            last_metrics = dict(step_metrics)
            modality_counts[modality] = modality_counts.get(modality, 0) + 1

            if self.global_step % self.config.log_every_steps == 0 or self.global_step == 1:
                dt = time.perf_counter() - step_t0
                current_lr = self.scheduler.get_last_lr()[0]
                print(
                    f"[stage {self.config.stage}] step={self.global_step}/{self.config.max_steps} "
                    f"mod={modality} loss={loss_val:.4f} lr={current_lr:.2e} dt={dt:.1f}s",
                    flush=True,
                )

            if self.global_step % self.config.save_every_steps == 0:
                ckpt_path = self.save_checkpoint(self.global_step)
                print(
                    f"[stage {self.config.stage}] saved checkpoint step={self.global_step} -> {ckpt_path}",
                    flush=True,
                )

        if self.global_step > start_step and self.global_step % self.config.save_every_steps != 0:
            self.save_checkpoint(self.global_step)

        return {
            "global_step": self.global_step,
            "stage": self.config.stage,
            "final_loss": losses[-1] if losses else 0.0,
            "mean_loss": sum(losses) / len(losses) if losses else 0.0,
            "contrastive_loss": last_metrics.get("contrastive_loss", 0.0),
            "distill_loss": last_metrics.get("distill_loss", 0.0),
            "ste_beta": last_ste_beta,
            "modality_counts": modality_counts,
        }


def _default_model_kwargs_from_config(cfg: TrainConfig, *, init_from_pretrained: bool) -> dict[str, Any]:
    model_kwargs: dict[str, Any] = {
        "embed_dim": cfg.embed_dim,
        "default_video_frames": cfg.num_video_frames,
        "use_tiny_test_backbones": cfg.use_tiny_test_backbones,
        "init_from_pretrained": init_from_pretrained,
    }
    if cfg.vision_text_backbone is not None:
        model_kwargs["vision_text_backbone"] = cfg.vision_text_backbone
    if cfg.audio_backbone is not None:
        model_kwargs["audio_backbone"] = cfg.audio_backbone
    if cfg.backbone_dim is not None:
        model_kwargs["backbone_dim"] = cfg.backbone_dim
    elif cfg.use_tiny_test_backbones:
        model_kwargs["backbone_dim"] = 64
        model_kwargs["temporal_layers"] = 1
        model_kwargs["temporal_heads"] = 4
    return model_kwargs


def _build_model_from_config(cfg: TrainConfig) -> OmniEmbedModel:
    if cfg.init_checkpoint:
        init_path = Path(cfg.init_checkpoint)
        # (i) Standard HuggingFace save_pretrained() directory.
        if init_path.is_dir() and (init_path / "config.json").is_file():
            return OmniEmbedModel.from_pretrained(str(init_path))

        # (ii) step_XXXXXXXX directory or trainer_state.pt file, or (iii) checkpoint root dir.
        state_path = _resolve_trainer_state_path(init_path)
        if state_path is not None:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            model_state = state["model_state_dict"]
            if any(".lora_A." in key or ".lora_B." in key for key in model_state):
                raise ValueError(
                    f"Checkpoint {state_path} contains unmerged LoRA weights; "
                    "pass a merged final_model/ directory as init_checkpoint instead."
                )
            saved_model_cfg = state.get("model_config")
            if isinstance(saved_model_cfg, Mapping):
                model_cfg_dict = dict(saved_model_cfg)
                model_cfg_dict["init_from_pretrained"] = False
                model_cfg = OmniEmbedConfig.from_dict(model_cfg_dict)
            else:
                model_cfg = OmniEmbedConfig(
                    **_default_model_kwargs_from_config(cfg, init_from_pretrained=False)
                )
            model = OmniEmbedModel(model_cfg)
            model.load_state_dict(model_state)
            return model

        if init_path.exists():
            raise FileNotFoundError(
                f"No pretrained model (config.json) or trainer checkpoint "
                f"({_CHECKPOINT_FILENAME}) found at {init_path}."
            )
        return OmniEmbedModel.from_pretrained(cfg.init_checkpoint)

    model_kwargs = _default_model_kwargs_from_config(
        cfg,
        init_from_pretrained=not cfg.use_tiny_test_backbones,
    )
    return OmniEmbedModel(OmniEmbedConfig(**model_kwargs))


def _build_processor_from_config(cfg: TrainConfig, model: OmniEmbedModel) -> OmniEmbedProcessor:
    if cfg.use_tiny_test_backbones:
        return OmniEmbedProcessor.create_stub()
    if cfg.init_checkpoint and (Path(cfg.init_checkpoint) / PROCESSOR_CONFIG_FILENAME).is_file():
        return OmniEmbedProcessor.from_pretrained(cfg.init_checkpoint)
    return OmniEmbedProcessor.from_pretrained(
        vision_text_backbone=model.config.vision_text_backbone,
        audio_backbone=model.config.audio_backbone,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``omni-embed-train``."""
    parser = argparse.ArgumentParser(
        prog="omni-embed-train",
        description="Run two-stage OmniEmbed training from a YAML configuration file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to training YAML config file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (e.g. 'cuda', 'cpu'). Defaults to CUDA if available.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional override for config max_steps.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming from the latest checkpoint in checkpoint_dir.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = TrainConfig.from_yaml(args.config)
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps

    torch.manual_seed(cfg.seed)
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    model = _build_model_from_config(cfg).to(device)
    processor = _build_processor_from_config(cfg, model)
    batch_sizes = {mod: cfg.virtual_batch_size for mod in VALID_MODALITIES}
    if cfg.video_batch_size is not None:
        batch_sizes["video"] = cfg.video_batch_size
    batcher = build_streaming_dataloader(
        registry_or_path=cfg.datasets_config,
        processor=processor,
        batch_sizes=batch_sizes,
        split="train",
        seed=cfg.seed,
        num_frames=cfg.num_video_frames,
        repeat=True,
    )

    trainer = OmniEmbedTrainer(model=model, config=cfg, batcher=batcher)
    if not args.no_resume:
        trainer.load_latest_checkpoint()

    metrics = trainer.train()
    if metrics["global_step"] > 0:
        trainer.save_final_model(
            merge_lora=(cfg.stage == 2),
            in_place=True,
            processor=processor,
        )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
