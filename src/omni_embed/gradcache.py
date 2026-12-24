"""Two-pass GradCache training step for large virtual contrastive batch sizes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

EncodeFn = Callable[[dict[str, Any]], torch.Tensor]
DistillAnchorFn = Callable[[torch.Tensor, dict[str, Any]], torch.Tensor]


def _infer_batch_size(batch: dict[str, Any], name: str) -> int:
    if not batch:
        raise ValueError(f"{name} must not be empty.")
    batch_size: int | None = None
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                continue
            length = int(value.shape[0])
        elif isinstance(value, (list, tuple)):
            length = len(value)
        else:
            continue

        if batch_size is None:
            batch_size = length
        elif length != batch_size:
            raise ValueError(
                f"Inconsistent batch size in {name}[{key!r}]: expected {batch_size}, got {length}."
            )

    if batch_size is None or batch_size <= 0:
        raise ValueError(f"Could not infer positive batch size from {name}.")
    return batch_size


def _slice_batch(batch: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    sliced: dict[str, Any] = {}
    for key, value in batch.items():
        if (isinstance(value, torch.Tensor) and value.ndim >= 1) or isinstance(
            value, (list, tuple)
        ):
            sliced[key] = value[start:end]
        else:
            sliced[key] = value
    return sliced


def _get_cuda_devices(batch_a: dict[str, Any], batch_b: dict[str, Any]) -> list[int]:
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return []
    devices: set[int] = {torch.cuda.current_device()}
    for batch in (batch_a, batch_b):
        for value in batch.values():
            if isinstance(value, torch.Tensor) and value.is_cuda:
                devices.add(value.device.index)
    return sorted(devices)


def _capture_rng_state(cuda_devices: list[int]) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    cpu_state = torch.get_rng_state()
    cuda_states = {dev: torch.cuda.get_rng_state(dev) for dev in cuda_devices}
    return cpu_state, cuda_states


def _restore_rng_state(state: tuple[torch.Tensor, dict[int, torch.Tensor]]) -> None:
    cpu_state, cuda_states = state
    torch.set_rng_state(cpu_state)
    for dev, dev_state in cuda_states.items():
        torch.cuda.set_rng_state(dev_state, dev)


class GradCacheStep:
    """Executes a two-pass GradCache contrastive step with optional anchor distillation.

    Pass 1 runs both encoders under ``torch.no_grad()`` in chunks of ``chunk_size``,
    saving per-chunk RNG states so dropout masks match in Pass 2. It then computes
    the full-batch contrastive loss on detached leaf embeddings to obtain embedding
    gradients and accumulate ``loss_fn`` parameter gradients.

    Pass 2 replays each chunk with gradients enabled, restoring the chunk's RNG
    state, and backpropagates cached embedding gradients (plus optional weighted
    anchor distillation loss on tower B chunks).
    """

    def __init__(self, loss_fn: nn.Module, chunk_size: int) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        self.loss_fn = loss_fn
        self.chunk_size = int(chunk_size)

    def step(
        self,
        encode_a_fn: EncodeFn,
        encode_b_fn: EncodeFn,
        batch_a: dict[str, Any],
        batch_b: dict[str, Any],
        distill_anchor_fn: DistillAnchorFn | None = None,
    ) -> tuple[float, dict[str, float]]:
        batch_size_a = _infer_batch_size(batch_a, "batch_a")
        batch_size_b = _infer_batch_size(batch_b, "batch_b")
        if batch_size_a != batch_size_b:
            raise ValueError(
                f"Mismatched batch sizes: batch_a has {batch_size_a}, batch_b has {batch_size_b}."
            )
        total_len = batch_size_a
        ranges = [
            (start, min(start + self.chunk_size, total_len))
            for start in range(0, total_len, self.chunk_size)
        ]
        cuda_devices = _get_cuda_devices(batch_a, batch_b)

        # Pass 1: cache detached embeddings without storing activation graphs.
        u_chunks: list[torch.Tensor] = []
        v_chunks: list[torch.Tensor] = []
        rng_states_a: list[tuple[torch.Tensor, dict[int, torch.Tensor]]] = []
        rng_states_b: list[tuple[torch.Tensor, dict[int, torch.Tensor]]] = []

        with torch.no_grad():
            for start, end in ranges:
                rng_states_a.append(_capture_rng_state(cuda_devices))
                u_chunks.append(encode_a_fn(_slice_batch(batch_a, start, end)))
            for start, end in ranges:
                rng_states_b.append(_capture_rng_state(cuda_devices))
                v_chunks.append(encode_b_fn(_slice_batch(batch_b, start, end)))

        u_leaf = torch.cat(u_chunks, dim=0).detach().requires_grad_(True)
        v_leaf = torch.cat(v_chunks, dim=0).detach().requires_grad_(True)

        contrastive_loss = self.loss_fn(u_leaf, v_leaf)
        contrastive_loss.backward()
        contrastive_loss_val = float(contrastive_loss.detach().item())

        u_grad = u_leaf.grad
        v_grad = v_leaf.grad

        # Pass 2: replay chunks with gradients enabled using matching RNG states.
        for (start, end), rng_state in zip(ranges, rng_states_a, strict=True):
            chunk_a = _slice_batch(batch_a, start, end)
            with torch.random.fork_rng(devices=cuda_devices):
                _restore_rng_state(rng_state)
                u_chunk = encode_a_fn(chunk_a)
            if u_chunk.requires_grad and u_grad is not None:
                torch.autograd.backward(u_chunk, u_grad[start:end])

        distill_loss_total = 0.0
        for (start, end), rng_state in zip(ranges, rng_states_b, strict=True):
            chunk_b = _slice_batch(batch_b, start, end)
            with torch.random.fork_rng(devices=cuda_devices):
                _restore_rng_state(rng_state)
                v_chunk = encode_b_fn(chunk_b)

            v_grad_chunk = None if v_grad is None else v_grad[start:end]
            if distill_anchor_fn is not None:
                chunk_len = end - start
                d_loss = distill_anchor_fn(v_chunk, chunk_b)
                weighted_d_loss = d_loss * (chunk_len / total_len)
                distill_loss_total += float(weighted_d_loss.detach().item())

                tensors: list[torch.Tensor] = []
                grad_tensors: list[torch.Tensor] = []
                if v_chunk.requires_grad and v_grad_chunk is not None:
                    tensors.append(v_chunk)
                    grad_tensors.append(v_grad_chunk)
                if weighted_d_loss.requires_grad:
                    tensors.append(weighted_d_loss)
                    grad_tensors.append(torch.ones_like(weighted_d_loss))
                if tensors:
                    torch.autograd.backward(tensors, grad_tensors)
            elif v_chunk.requires_grad and v_grad_chunk is not None:
                torch.autograd.backward(v_chunk, v_grad_chunk)

        total_loss = contrastive_loss_val + distill_loss_total
        metrics = {
            "loss": total_loss,
            "contrastive_loss": contrastive_loss_val,
            "distill_loss": distill_loss_total,
        }
        return total_loss, metrics
