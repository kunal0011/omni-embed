"""Streaming dataset registry, resilient decoder, modality batcher, and preflight checker."""

from __future__ import annotations

import argparse
import io
import json
import logging
import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import datasets
import numpy as np
import soundfile as sf
import torch
import yaml
from PIL import Image

from omni_embed.processing_omni_embed import (
    OmniEmbedProcessor,
    _decode_video_frames_from_container,
    load_audio_waveform,
    load_video_frames,
)

logger = logging.getLogger(__name__)

VALID_MODALITIES: tuple[str, ...] = ("text", "image", "video", "audio")
DEFAULT_MODALITY_WEIGHTS: dict[str, float] = {
    "video": 0.30,
    "audio": 0.30,
    "image": 0.25,
    "text": 0.15,
}
_METADATA_KEYS = frozenset({"modality_weights", "weights"})


@dataclass(frozen=True)
class DatasetSpec:
    """Configuration for a single Hugging Face streaming dataset source."""

    name: str
    hf_id: str
    subset: str | None = None
    split: str = "train"
    modality: str = "text"
    media_col: str | None = None
    text_col: str = "text"
    weight: float = 1.0
    streaming: bool = True
    revision: str | None = None
    enabled: bool = True


def _load_yaml_mapping(yaml_path: str | Path) -> dict[str, Any]:
    path = Path(yaml_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected YAML mapping in {path}, got {type(raw).__name__}.")
    return dict(raw)


def load_modality_weights(yaml_path: str | Path) -> dict[str, float]:
    """Load modality sampling weights from ``datasets.yaml``."""
    raw = _load_yaml_mapping(yaml_path)
    weights_raw = raw.get("modality_weights") or raw.get("weights")
    if weights_raw is None:
        return dict(DEFAULT_MODALITY_WEIGHTS)
    if not isinstance(weights_raw, Mapping):
        raise TypeError("modality_weights must be a mapping of modality -> positive float.")
    weights: dict[str, float] = {}
    for mod, value in weights_raw.items():
        if mod not in VALID_MODALITIES:
            raise ValueError(f"Unknown modality {mod!r} in modality_weights.")
        weight = float(value)
        if weight <= 0:
            raise ValueError(f"Weight for modality {mod!r} must be positive, got {weight}.")
        weights[mod] = weight
    return weights


def load_dataset_registry(yaml_path: str | Path) -> dict[str, dict[str, list[DatasetSpec]]]:
    """Parse ``datasets.yaml`` into ``{split: {modality: [DatasetSpec, ...]}}``."""
    raw = _load_yaml_mapping(yaml_path)
    registry: dict[str, dict[str, list[DatasetSpec]]] = {}

    for split_name, split_body in raw.items():
        if split_name in _METADATA_KEYS:
            continue
        if not isinstance(split_body, Mapping):
            raise TypeError(
                f"Expected mapping for split {split_name!r}, got {type(split_body).__name__}."
            )
        modality_map: dict[str, list[DatasetSpec]] = {}
        for mod_name, entries in split_body.items():
            if mod_name not in VALID_MODALITIES:
                raise ValueError(
                    f"Unknown modality {mod_name!r} in split {split_name!r}; "
                    f"expected one of {VALID_MODALITIES}."
                )
            if not isinstance(entries, list):
                raise TypeError(
                    f"Expected list of dataset specs for {split_name}.{mod_name}, "
                    f"got {type(entries).__name__}."
                )
            specs: list[DatasetSpec] = []
            seen_names: set[str] = set()
            for idx, entry in enumerate(entries):
                if not isinstance(entry, Mapping):
                    raise TypeError(
                        f"Expected mapping at {split_name}.{mod_name}[{idx}], "
                        f"got {type(entry).__name__}."
                    )
                weight = float(entry.get("weight", 1.0))
                if weight <= 0:
                    raise ValueError(
                        f"Weight must be positive for {split_name}.{mod_name}[{idx}], got {weight}."
                    )
                modality = str(entry.get("modality", mod_name))
                if modality != mod_name:
                    raise ValueError(
                        f"Spec modality {modality!r} does not match section {mod_name!r}."
                    )
                name = str(entry["name"])
                if name in seen_names:
                    raise ValueError(
                        f"Duplicate dataset name {name!r} in {split_name}.{mod_name}."
                    )
                seen_names.add(name)
                specs.append(
                    DatasetSpec(
                        name=name,
                        hf_id=str(entry["hf_id"]),
                        subset=entry.get("subset"),
                        split=str(entry.get("split", split_name)),
                        modality=modality,
                        media_col=entry.get("media_col"),
                        text_col=str(entry.get("text_col", "text")),
                        weight=weight,
                        streaming=bool(entry.get("streaming", True)),
                        revision=entry.get("revision"),
                        enabled=bool(entry.get("enabled", True)),
                    )
                )
            modality_map[mod_name] = specs
        registry[str(split_name)] = modality_map

    return registry


class ResilientModalityStream:
    """Iterable wrapper that catches and skips corrupted samples with a circuit breaker."""

    def __init__(
        self,
        iterable: Iterable[Any],
        decode_fn: Callable[[Any], Any],
        max_consecutive_errors: int = 32,
    ) -> None:
        if max_consecutive_errors <= 0:
            raise ValueError(
                f"max_consecutive_errors must be positive, got {max_consecutive_errors}."
            )
        self.iterable = iterable
        self.decode_fn = decode_fn
        self.max_consecutive_errors = max_consecutive_errors
        self.skipped_count = 0
        self.consecutive_errors = 0

    def __iter__(self) -> Iterator[Any]:
        self.consecutive_errors = 0
        for item in self.iterable:
            try:
                decoded = self.decode_fn(item)
            except Exception as exc:
                self.skipped_count += 1
                self.consecutive_errors += 1
                logger.warning(
                    "Skipping corrupted sample (%d consecutive, %d total): %s: %s",
                    self.consecutive_errors,
                    self.skipped_count,
                    type(exc).__name__,
                    exc,
                )
                if self.consecutive_errors >= self.max_consecutive_errors:
                    raise RuntimeError(
                        f"Aborting stream after {self.consecutive_errors} consecutive "
                        f"decode errors (last error: {type(exc).__name__}: {exc})."
                    ) from exc
                continue
            self.consecutive_errors = 0
            yield decoded


class RoundRobinModalityBatcher:
    """Yields modality-homogeneous batches via smooth weighted round-robin scheduling."""

    def __init__(
        self,
        modality_iterators: dict[str, Iterator[Any]],
        weights: dict[str, float],
        batch_sizes: dict[str, int],
        seed: int = 42,
        drop_last: bool = True,
    ) -> None:
        if not modality_iterators:
            raise ValueError("modality_iterators must not be empty.")

        self._iterators: dict[str, Iterator[Any]] = dict(modality_iterators)
        self._weights: dict[str, float] = {}
        self._batch_sizes: dict[str, int] = {}
        for mod in self._iterators:
            weight = float(weights.get(mod, 0.0))
            if weight <= 0:
                raise ValueError(f"weight for modality {mod!r} must be positive, got {weight}.")
            batch_size = int(batch_sizes.get(mod, 0))
            if batch_size <= 0:
                raise ValueError(
                    f"batch_size for modality {mod!r} must be positive, got {batch_size}."
                )
            self._weights[mod] = weight
            self._batch_sizes[mod] = batch_size

        self.drop_last = drop_last
        self._order: list[str] = list(self._iterators.keys())
        rng = random.Random(seed)
        rng.shuffle(self._order)
        self._current_weights: dict[str, float] = {mod: 0.0 for mod in self._order}

    def __iter__(self) -> Iterator[tuple[str, list[Any]]]:
        return self

    def _select_modality(self) -> str:
        total = sum(self._weights[m] for m in self._order)
        for mod in self._order:
            self._current_weights[mod] += self._weights[mod]
        selected = max(self._order, key=lambda m: self._current_weights[m])
        self._current_weights[selected] -= total
        return selected

    def _drop_modality(self, mod: str) -> None:
        self._order.remove(mod)
        self._iterators.pop(mod, None)
        self._weights.pop(mod, None)
        self._batch_sizes.pop(mod, None)
        self._current_weights.pop(mod, None)

    def __next__(self) -> tuple[str, list[Any]]:
        while self._order:
            mod = self._select_modality()
            iterator = self._iterators[mod]
            target_size = self._batch_sizes[mod]
            batch: list[Any] = []
            exhausted = False
            for _ in range(target_size):
                try:
                    batch.append(next(iterator))
                except StopIteration:
                    exhausted = True
                    break

            if exhausted:
                self._drop_modality(mod)
                if batch and not self.drop_last:
                    return mod, batch
                continue

            return mod, batch

        raise StopIteration


def _extract_text(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
        if text:
            return text
        raise ValueError("Empty text field.")
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for entry in value:
            if isinstance(entry, str) and entry.strip():
                return entry.strip()
        raise ValueError("Text sequence contains no non-empty strings.")
    raise ValueError(f"Unsupported text field type: {type(value).__name__}.")


def normalize_sample(item: Mapping[str, Any], spec: DatasetSpec) -> tuple[Any, str]:
    """Extract and validate ``(media, text)`` from a raw dataset row."""
    if spec.text_col not in item:
        raise KeyError(f"Missing text column {spec.text_col!r} in dataset {spec.name!r}.")
    text = _extract_text(item[spec.text_col])

    if spec.media_col is None or spec.media_col not in item:
        raise KeyError(f"Missing media column {spec.media_col!r} in dataset {spec.name!r}.")
    media = item[spec.media_col]
    if media is None:
        raise ValueError(f"Missing media value in column {spec.media_col!r}.")

    if spec.modality == "text":
        media = _extract_text(media)

    return media, text


def _open_hf_dataset(spec: DatasetSpec) -> Iterable[Any]:
    kwargs: dict[str, Any] = {
        "name": spec.subset,
        "split": spec.split,
        "streaming": spec.streaming,
    }
    if spec.revision is not None:
        kwargs["revision"] = spec.revision
    ds = datasets.load_dataset(spec.hf_id, **kwargs)
    if (
        spec.modality in ("image", "audio", "video")
        and spec.media_col is not None
        and hasattr(ds, "cast_column")
    ):
        feature: Any | None = None
        if spec.modality == "image":
            feature = datasets.Image(decode=False)
        elif spec.modality == "audio":
            feature = datasets.Audio(decode=False)
        elif spec.modality == "video" and hasattr(datasets, "Video"):
            feature = datasets.Video(decode=False)
        if feature is not None:
            try:
                ds = ds.cast_column(spec.media_col, feature)
            except (KeyError, TypeError, ValueError) as exc:
                logger.debug(
                    "Could not cast column %r to decode=False for %s: %s",
                    spec.media_col,
                    spec.name,
                    exc,
                )
    return ds


def _decode_audio_bytes_with_av(
    raw_bytes: bytes,
    target_sr: int,
    max_seconds: float | None = 10.0,
) -> np.ndarray:
    max_samples = round(max_seconds * target_sr) if max_seconds is not None else None
    container = av.open(io.BytesIO(raw_bytes))
    try:
        if not container.streams.audio:
            raise ValueError("No audio stream found in audio bytes.")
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
        raise ValueError("Empty audio waveform.")
    mono = np.concatenate(chunks, axis=0)
    if max_samples is not None and mono.shape[0] > max_samples:
        mono = mono[:max_samples]
    if mono.size == 0:
        raise ValueError("Empty audio waveform.")
    return np.ascontiguousarray(mono, dtype=np.float32)


def _decode_audio_bytes(
    raw_bytes: bytes,
    target_sr: int,
    max_seconds: float = 10.0,
) -> np.ndarray:
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if mono.size == 0:
            raise ValueError("Empty audio waveform.")
        return load_audio_waveform(
            {"array": mono, "sampling_rate": int(sr)},
            target_sr=target_sr,
            max_seconds=max_seconds,
        )
    except sf.LibsndfileError:
        return _decode_audio_bytes_with_av(raw_bytes, target_sr=target_sr, max_seconds=max_seconds)


def _decode_raw_media(
    media: Any,
    modality: str,
    *,
    num_frames: int = 1,
    target_sr: int = 48000,
    max_audio_seconds: float = 10.0,
) -> Any:
    """Decode raw ``bytes``/``path``/HF dicts eagerly so errors occur inside ``decode_fn``."""
    if modality == "image":
        if isinstance(media, Mapping) and ("bytes" in media or "path" in media):
            raw_bytes = media.get("bytes")
            raw_path = media.get("path")
            if raw_bytes is not None:
                with Image.open(io.BytesIO(bytes(raw_bytes))) as img:
                    return img.convert("RGB")
            if raw_path is not None:
                with Image.open(raw_path) as img:
                    return img.convert("RGB")
            raise ValueError("Image dict has neither 'bytes' nor 'path'.")
        if isinstance(media, (bytes, bytearray)):
            with Image.open(io.BytesIO(bytes(media))) as img:
                return img.convert("RGB")
        if isinstance(media, (str, Path)):
            with Image.open(media) as img:
                return img.convert("RGB")
        return media

    if modality == "audio":
        if isinstance(media, Mapping) and "array" not in media and (
            "bytes" in media or "path" in media
        ):
            raw_bytes = media.get("bytes")
            raw_path = media.get("path")
            if raw_bytes is not None:
                return _decode_audio_bytes(
                    bytes(raw_bytes),
                    target_sr=target_sr,
                    max_seconds=max_audio_seconds,
                )
            if raw_path is not None:
                wav = load_audio_waveform(
                    raw_path,
                    target_sr=target_sr,
                    max_seconds=max_audio_seconds,
                )
                if wav.size == 0:
                    raise ValueError("Empty audio waveform.")
                return wav
            raise ValueError("Audio dict has neither 'bytes', 'path', nor 'array'.")
        if isinstance(media, (bytes, bytearray)):
            return _decode_audio_bytes(
                bytes(media),
                target_sr=target_sr,
                max_seconds=max_audio_seconds,
            )
        wav = load_audio_waveform(
            dict(media) if isinstance(media, Mapping) else media,
            target_sr=target_sr,
            max_seconds=max_audio_seconds,
        )
        if wav.size == 0:
            raise ValueError("Empty audio waveform.")
        return wav

    if modality == "video":
        if isinstance(media, Mapping) and ("bytes" in media or "path" in media):
            raw_bytes = media.get("bytes")
            raw_path = media.get("path")
            if raw_bytes is not None:
                container = av.open(io.BytesIO(bytes(raw_bytes)))
                try:
                    if not container.streams.video:
                        raise ValueError("No video stream found in video bytes.")
                    frames = _decode_video_frames_from_container(container, num_frames)
                finally:
                    container.close()
                if not frames:
                    raise ValueError("Video bytes contain no decodable frames.")
                return frames
            if raw_path is not None:
                frames, _ = load_video_frames(raw_path, num_frames=num_frames)
                return frames
            raise ValueError("Video dict has neither 'bytes' nor 'path'.")
        frames, _ = load_video_frames(media, num_frames=num_frames)
        return frames

    if modality == "text":
        return media

    raise ValueError(f"Unsupported modality {modality!r}.")


def _decode_media_item(
    item: Mapping[str, Any],
    spec: DatasetSpec,
    processor: OmniEmbedProcessor,
    num_frames: int,
) -> tuple[dict[str, torch.Tensor], str]:
    media, text = normalize_sample(item, spec)
    decoded_media = _decode_raw_media(
        media,
        spec.modality,
        num_frames=num_frames,
        target_sr=processor.audio_sample_rate,
        max_audio_seconds=processor.max_audio_seconds,
    )
    if spec.modality == "image":
        media_tensors = processor(images=[decoded_media], return_tensors="pt")
    elif spec.modality == "video":
        media_tensors = processor(videos=[decoded_media], num_frames=num_frames, return_tensors="pt")
    elif spec.modality == "audio":
        media_tensors = processor(audios=[decoded_media], return_tensors="pt")
    elif spec.modality == "text":
        media_tensors = processor(text=[decoded_media], return_tensors="pt")
    else:
        raise ValueError(f"Unsupported modality {spec.modality!r}.")
    return media_tensors, text


def _collate_tensor_dicts(items: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not items:
        raise ValueError("Cannot collate an empty batch.")
    keys = list(items[0].keys())
    return {key: torch.cat([item[key] for item in items], dim=0) for key in keys}


def _open_modality_iterator(
    specs: Sequence[DatasetSpec],
    processor: OmniEmbedProcessor,
    *,
    num_frames: int,
    max_consecutive_errors: int,
    seed: int,
    repeat: bool,
) -> Iterator[tuple[dict[str, torch.Tensor], str]]:
    enabled_specs = [s for s in specs if s.enabled]
    if not enabled_specs:
        raise RuntimeError("No enabled dataset candidates configured for modality.")

    opened_streams: list[tuple[DatasetSpec, Iterator[tuple[dict[str, torch.Tensor], str]]]] = []
    errors: list[str] = []

    for spec in enabled_specs:
        try:
            raw_ds = _open_hf_dataset(spec)
        except Exception as exc:  # noqa: BLE001 — fall back across HF Hub/network/schema errors
            msg = f"{spec.name} ({spec.hf_id}): {type(exc).__name__}: {exc}"
            logger.warning("Failed to open candidate dataset %s; trying next fallback.", msg)
            errors.append(msg)
            continue

        def _make_stream_iter(
            dataset_obj: Iterable[Any],
            dataset_spec: DatasetSpec,
        ) -> Iterator[tuple[dict[str, torch.Tensor], str]]:
            def _decode(row: Mapping[str, Any]) -> tuple[dict[str, torch.Tensor], str]:
                return _decode_media_item(row, dataset_spec, processor, num_frames=num_frames)

            while True:
                stream = ResilientModalityStream(
                    dataset_obj,
                    decode_fn=_decode,
                    max_consecutive_errors=max_consecutive_errors,
                )
                yielded = 0
                for decoded in stream:
                    yielded += 1
                    yield decoded
                if not repeat or yielded == 0:
                    break
                dataset_obj = _open_hf_dataset(dataset_spec)

        opened_streams.append((spec, _make_stream_iter(raw_ds, spec)))

    if not opened_streams:
        raise RuntimeError(
            "All dataset candidates failed to open: " + "; ".join(errors)
        )

    if len(opened_streams) == 1:
        return opened_streams[0][1]

    stream_map = {f"{idx}:{s.name}": it for idx, (s, it) in enumerate(opened_streams)}
    weight_map = {f"{idx}:{s.name}": s.weight for idx, (s, _) in enumerate(opened_streams)}
    interleaver = RoundRobinModalityBatcher(
        modality_iterators=stream_map,
        weights=weight_map,
        batch_sizes={key: 1 for key in stream_map},
        seed=seed,
    )
    return (batch[0] for _, batch in interleaver)


def build_streaming_dataloader(
    registry_or_path: str | Path | dict[str, dict[str, list[DatasetSpec]]],
    processor: OmniEmbedProcessor,
    batch_sizes: dict[str, int],
    split: str = "train",
    weights: dict[str, float] | None = None,
    seed: int = 42,
    max_consecutive_errors: int = 32,
    num_frames: int = 8,
    repeat: bool = False,
) -> Iterator[tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
    """Stream modality-homogeneous batches as ``(modality, media_inputs, text_inputs)``."""
    if isinstance(registry_or_path, (str, Path)):
        registry = load_dataset_registry(registry_or_path)
        if weights is None:
            weights = load_modality_weights(registry_or_path)
    else:
        registry = registry_or_path
        if weights is None:
            weights = dict(DEFAULT_MODALITY_WEIGHTS)

    if split not in registry:
        raise KeyError(f"Split {split!r} not found in dataset registry.")

    split_specs = registry[split]
    modality_iterators: dict[str, Iterator[tuple[dict[str, torch.Tensor], str]]] = {}
    active_weights: dict[str, float] = {}
    active_batch_sizes: dict[str, int] = {}

    for idx, (modality, specs) in enumerate(split_specs.items()):
        if modality not in batch_sizes:
            continue
        modality_iterators[modality] = _open_modality_iterator(
            specs,
            processor,
            num_frames=num_frames,
            max_consecutive_errors=max_consecutive_errors,
            seed=seed + idx,
            repeat=repeat,
        )
        active_weights[modality] = float(weights.get(modality, DEFAULT_MODALITY_WEIGHTS[modality]))
        active_batch_sizes[modality] = int(batch_sizes[modality])

    batcher = RoundRobinModalityBatcher(
        modality_iterators=modality_iterators,
        weights=active_weights,
        batch_sizes=active_batch_sizes,
        seed=seed,
    )

    for modality, batch_items in batcher:
        media_dicts = [pair[0] for pair in batch_items]
        texts = [pair[1] for pair in batch_items]
        media_inputs = _collate_tensor_dicts(media_dicts)
        text_inputs = processor(text=texts, return_tensors="pt")
        yield modality, media_inputs, text_inputs


def check_datasets(
    yaml_path: str | Path,
    num_probe_samples: int = 5,
) -> dict[str, dict[str, Any]]:
    """Probe each configured dataset in streaming mode and report schema/decode status."""
    if num_probe_samples <= 0:
        raise ValueError(f"num_probe_samples must be positive, got {num_probe_samples}.")

    registry = load_dataset_registry(yaml_path)
    report: dict[str, dict[str, Any]] = {}

    for split_name, modality_map in registry.items():
        for modality, specs in modality_map.items():
            for spec in specs:
                key = f"{split_name}/{modality}/{spec.name}"
                entry: dict[str, Any] = {
                    "hf_id": spec.hf_id,
                    "subset": spec.subset,
                    "split": spec.split,
                    "modality": modality,
                    "decoded_samples": 0,
                    "failed_samples": 0,
                    "sample_keys": [],
                    "errors": [],
                }
                if not spec.enabled:
                    entry["status"] = "skipped"
                    report[key] = entry
                    continue

                try:
                    ds = _open_hf_dataset(spec)
                    decoded = 0
                    failed = 0
                    sample_keys: list[str] = []
                    sample_errors: list[str] = []
                    for row in ds:
                        if not sample_keys and isinstance(row, Mapping):
                            sample_keys = sorted(str(k) for k in row)
                        try:
                            media, _ = normalize_sample(row, spec)
                            _decode_raw_media(media, spec.modality, num_frames=1)
                            decoded += 1
                        except Exception as exc:  # noqa: BLE001 — capture per-sample decode failure and continue probing
                            failed += 1
                            sample_errors.append(f"{type(exc).__name__}: {exc}")
                        if decoded + failed >= num_probe_samples:
                            break
                    entry["sample_keys"] = sample_keys
                    entry["decoded_samples"] = decoded
                    entry["failed_samples"] = failed
                    entry["errors"] = sample_errors
                    if decoded == 0:
                        entry["status"] = "error"
                        entry["error"] = (
                            sample_errors[0]
                            if sample_errors
                            else "Dataset stream yielded 0 valid samples."
                        )
                    else:
                        entry["status"] = "ok"
                except Exception as exc:  # noqa: BLE001 — report any streaming/decode error in preflight
                    entry["status"] = "error"
                    entry["error"] = f"{type(exc).__name__}: {exc}"

                report[key] = entry

    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``omni-embed-check-data``."""
    parser = argparse.ArgumentParser(
        prog="omni-embed-check-data",
        description="Preflight streaming probe for OmniEmbed dataset registry.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/datasets.yaml",
        help="Path to datasets.yaml registry file.",
    )
    parser.add_argument(
        "--num-probe-samples",
        type=int,
        default=5,
        help="Number of samples to probe per dataset.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report to stdout.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = check_datasets(args.config, num_probe_samples=args.num_probe_samples)
    has_error = any(info.get("status") == "error" for info in report.values())

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for key, info in report.items():
            status = info["status"].upper()
            extra = (
                f"decoded={info['decoded_samples']} failed={info.get('failed_samples', 0)}"
                if info["status"] == "ok"
                else info.get("error", "")
            )
            print(f"[{status}] {key} ({info['hf_id']}): {extra}")

    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
