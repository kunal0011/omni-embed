"""Loss functions for Matryoshka, binary QAT, SigLIP, and anchor distillation training."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from omni_embed.quantization import (
    MATRYOSHKA_DIMS,
    BinaryQuantizerSTE,
    truncate_and_normalize,
)


def _validate_pair_embeddings(u: torch.Tensor, v: torch.Tensor) -> None:
    if u.ndim != 2 or v.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding tensors [B, D], got shapes {tuple(u.shape)} and {tuple(v.shape)}."
        )
    if u.shape != v.shape:
        raise ValueError(
            f"Mismatched embedding shapes: {tuple(u.shape)} vs {tuple(v.shape)}."
        )
    if u.shape[0] == 0:
        raise ValueError("Cannot compute loss on an empty batch (batch size 0).")


class SigLIPLoss(nn.Module):
    """Pairwise sigmoid contrastive loss (SigLIP) with learnable scale and bias."""

    def __init__(
        self,
        init_logit_scale: float = math.log(10.0),
        init_logit_bias: float = -10.0,
    ) -> None:
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(float(init_logit_scale)))
        self.logit_bias = nn.Parameter(torch.tensor(float(init_logit_bias)))

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        _validate_pair_embeddings(u, v)
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            u_f = u.float()
            v_f = v.float()
            scale = self.logit_scale.float().exp().clamp(max=100.0)
            bias = self.logit_bias.float()
            logits = (u_f @ v_f.T) * scale + bias
            batch_size = u_f.shape[0]
            targets = 2.0 * torch.eye(batch_size, device=logits.device, dtype=logits.dtype) - 1.0
            return -F.logsigmoid(targets * logits).sum() / batch_size


class MatryoshkaBinarySigLIPLoss(nn.Module):
    """Summed Matryoshka SigLIP loss with optional STE binary QAT term."""

    def __init__(
        self,
        matryoshka_dims: tuple[int, ...] = MATRYOSHKA_DIMS,
        binary_weight: float = 0.0,
        ste_beta: float | None = None,
        init_logit_scale: float = math.log(10.0),
        init_logit_bias: float = -10.0,
    ) -> None:
        super().__init__()
        if not matryoshka_dims:
            raise ValueError("matryoshka_dims must be non-empty.")
        if binary_weight < 0.0:
            raise ValueError(f"binary_weight must be non-negative, got {binary_weight}.")
        if ste_beta is not None and ste_beta <= 0.0:
            raise ValueError(f"ste_beta must be positive when set, got {ste_beta}.")
        self.matryoshka_dims = tuple(matryoshka_dims)
        self.binary_weight = float(binary_weight)
        self.ste_beta = ste_beta
        self.siglip = SigLIPLoss(
            init_logit_scale=init_logit_scale,
            init_logit_bias=init_logit_bias,
        )

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        _validate_pair_embeddings(u, v)
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            u_f = u.float()
            v_f = v.float()
            total: torch.Tensor | None = None
            for dim in self.matryoshka_dims:
                u_d = truncate_and_normalize(u_f, dim=dim, allowed_dims=self.matryoshka_dims)
                v_d = truncate_and_normalize(v_f, dim=dim, allowed_dims=self.matryoshka_dims)
                term = self.siglip(u_d, v_d)
                if self.binary_weight > 0.0:
                    u_bin = F.normalize(BinaryQuantizerSTE.apply(u_d, self.ste_beta), p=2, dim=-1)
                    v_bin = F.normalize(BinaryQuantizerSTE.apply(v_d, self.ste_beta), p=2, dim=-1)
                    term = term + self.binary_weight * self.siglip(u_bin, v_bin)
                total = term if total is None else total + term
            assert total is not None
            return total


class AnchorDistillationLoss(nn.Module):
    """Cosine distillation loss anchoring student embeddings to a frozen teacher."""

    def __init__(self, weight: float = 0.2) -> None:
        super().__init__()
        if weight < 0.0:
            raise ValueError(f"weight must be non-negative, got {weight}.")
        self.weight = float(weight)

    def forward(self, z_student: torch.Tensor, z_teacher: torch.Tensor) -> torch.Tensor:
        _validate_pair_embeddings(z_student, z_teacher)
        with torch.amp.autocast(device_type=z_student.device.type, enabled=False):
            cos_sim = F.cosine_similarity(z_student.float(), z_teacher.detach().float(), dim=-1)
            return self.weight * (1.0 - cos_sim).mean()
