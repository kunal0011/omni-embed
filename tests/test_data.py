from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from omni_embed.data import (
    DatasetSpec,
    ResilientModalityStream,
    RoundRobinModalityBatcher,
    build_streaming_dataloader,
    check_datasets,
    load_dataset_registry,
    load_modality_weights,
    main,
)
from omni_embed.processing_omni_embed import OmniEmbedProcessor


def test_resilient_stream_skips_corrupted_samples_and_tracks_count():
    raw = [{"id": 0}, {"id": "bad"}, {"id": 2}, {"id": "bad"}, {"id": 4}]

    def decode(item):
        if item["id"] == "bad":
            raise ValueError("corrupted media")
        return item["id"] * 10

    stream = ResilientModalityStream(raw, decode_fn=decode, max_consecutive_errors=3)
    out = list(stream)
    assert out == [0, 20, 40]
    assert stream.skipped_count == 2


def test_resilient_stream_raises_if_all_samples_fail():
    raw = [{"id": "bad"} for _ in range(5)]
    stream = ResilientModalityStream(
        raw,
        decode_fn=lambda _: (_ for _ in ()).throw(OSError("fail")),
        max_consecutive_errors=3,
    )
    with pytest.raises(RuntimeError, match="consecutive"):
        list(stream)


def test_round_robin_batcher_yields_modality_homogeneous_batches():
    iters = {
        "image": iter([f"img_{i}" for i in range(10)]),
        "audio": iter([f"aud_{i}" for i in range(10)]),
    }
    batcher = RoundRobinModalityBatcher(
        modality_iterators=iters,
        weights={"image": 0.5, "audio": 0.5},
        batch_sizes={"image": 2, "audio": 3},
        seed=42,
    )
    batches = [next(batcher) for _ in range(4)]
    for mod, items in batches:
        assert mod in ("image", "audio")
        assert len(items) == (2 if mod == "image" else 3)
        assert all(x.startswith("img_" if mod == "image" else "aud_") for x in items)


def test_round_robin_batcher_drops_exhausted_modality_and_stops():
    iters = {
        "image": iter(["img_0", "img_1"]),
        "audio": iter(["aud_0", "aud_1", "aud_2", "aud_3"]),
    }
    batcher = RoundRobinModalityBatcher(
        modality_iterators=iters,
        weights={"image": 0.5, "audio": 0.5},
        batch_sizes={"image": 2, "audio": 2},
        seed=0,
    )
    batches = list(batcher)
    assert len(batches) == 3
    mods = [m for m, _ in batches]
    assert mods.count("image") == 1
    assert mods.count("audio") == 2


def test_round_robin_batcher_validates_inputs():
    with pytest.raises(ValueError, match="empty"):
        RoundRobinModalityBatcher({}, weights={}, batch_sizes={})
    with pytest.raises(ValueError, match="batch_size"):
        RoundRobinModalityBatcher(
            {"image": iter([1, 2])},
            weights={"image": 1.0},
            batch_sizes={"image": 0},
        )
    with pytest.raises(ValueError, match="weight"):
        RoundRobinModalityBatcher(
            {"image": iter([1, 2])},
            weights={"image": 0.0},
            batch_sizes={"image": 1},
        )


def test_default_datasets_yaml_loads_all_four_modalities():
    reg = load_dataset_registry("configs/datasets.yaml")
    assert set(reg["train"].keys()) == {"image", "video", "audio", "text"}
    assert set(reg["eval"].keys()) == {"image", "video", "audio"}
    for split in ("train", "eval"):
        for mod, specs in reg[split].items():
            assert len(specs) >= 1
            for spec in specs:
                assert isinstance(spec, DatasetSpec)
                assert spec.modality == mod
                assert spec.streaming is True
                assert spec.weight > 0

    weights = load_modality_weights("configs/datasets.yaml")
    assert set(weights.keys()) == {"image", "video", "audio", "text"}
    assert weights["video"] == pytest.approx(0.30)
    assert weights["audio"] == pytest.approx(0.30)
    assert weights["image"] == pytest.approx(0.25)
    assert weights["text"] == pytest.approx(0.15)


def test_build_streaming_dataloader_yields_processed_tensors_for_all_modalities():
    def _fake_load_dataset(hf_id, name=None, split="train", streaming=True, **kwargs):
        assert streaming is True
        if hf_id == "fake/image":
            return [
                {"image": Image.new("RGB", (16, 16), color=(i * 10, 0, 0)), "caption": f"img {i}"}
                for i in range(4)
            ]
        if hf_id == "fake/video":
            return [
                {
                    "video": [Image.new("RGB", (16, 16), color=(0, j * 10, 0)) for j in range(3)],
                    "caption": f"vid {i}",
                }
                for i in range(4)
            ]
        if hf_id == "fake/audio":
            return [
                {
                    "audio": {
                        "array": np.sin(np.linspace(0, 10, 4800, dtype=np.float32)),
                        "sampling_rate": 48000,
                    },
                    "caption": [f"aud {i}", f"alt aud {i}"],
                }
                for i in range(4)
            ]
        if hf_id == "fake/text":
            return [{"anchor": f"query {i}", "positive": f"doc {i}"} for i in range(4)]
        raise ValueError(f"Unexpected dataset {hf_id}")

    registry = {
        "train": {
            "image": [
                DatasetSpec(
                    name="fake_img",
                    hf_id="fake/image",
                    subset=None,
                    split="train",
                    modality="image",
                    media_col="image",
                    text_col="caption",
                    weight=1.0,
                )
            ],
            "video": [
                DatasetSpec(
                    name="fake_vid",
                    hf_id="fake/video",
                    subset=None,
                    split="train",
                    modality="video",
                    media_col="video",
                    text_col="caption",
                    weight=1.0,
                )
            ],
            "audio": [
                DatasetSpec(
                    name="fake_aud",
                    hf_id="fake/audio",
                    subset=None,
                    split="train",
                    modality="audio",
                    media_col="audio",
                    text_col="caption",
                    weight=1.0,
                )
            ],
            "text": [
                DatasetSpec(
                    name="fake_txt",
                    hf_id="fake/text",
                    subset=None,
                    split="train",
                    modality="text",
                    media_col="anchor",
                    text_col="positive",
                    weight=1.0,
                )
            ],
        }
    }
    proc = OmniEmbedProcessor.create_stub(image_size=16, max_length=12, sample_rate=48000)

    with patch("datasets.load_dataset", side_effect=_fake_load_dataset):
        loader = build_streaming_dataloader(
            registry_or_path=registry,
            processor=proc,
            batch_sizes={"image": 2, "video": 2, "audio": 2, "text": 2},
            split="train",
            weights={"image": 0.25, "video": 0.25, "audio": 0.25, "text": 0.25},
            seed=7,
            num_frames=4,
        )
        seen: dict[str, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
        for mod, media_inputs, text_inputs in loader:
            seen.setdefault(mod, (media_inputs, text_inputs))

    assert set(seen.keys()) == {"image", "video", "audio", "text"}
    assert seen["image"][0]["pixel_values"].shape == (2, 3, 16, 16)
    assert seen["video"][0]["video_pixel_values"].shape == (2, 4, 3, 16, 16)
    assert seen["audio"][0]["input_features"].ndim == 4
    assert seen["audio"][0]["input_features"].shape[0] == 2
    assert seen["text"][0]["input_ids"].shape == (2, 12)
    assert seen["text"][0]["attention_mask"].shape == (2, 12)
    for mod in ("image", "video", "audio", "text"):
        assert seen[mod][1]["input_ids"].shape == (2, 12)
        assert seen[mod][1]["attention_mask"].shape == (2, 12)


def test_build_streaming_dataloader_skips_bad_items_and_falls_back_to_next_candidate():
    def _fake_load_dataset(hf_id, name=None, split="train", streaming=True, **kwargs):
        if hf_id == "broken/image":
            raise RuntimeError("repo not found")
        if hf_id == "good/image":
            return [
                {"image": None, "caption": "missing"},
                {"image": Image.new("RGB", (8, 8)), "caption": ""},
                {"image": Image.new("RGB", (8, 8)), "caption": "ok 1"},
                {"image": Image.new("RGB", (8, 8)), "caption": "ok 2"},
            ]
        raise AssertionError(hf_id)

    registry = {
        "train": {
            "image": [
                DatasetSpec("broken", "broken/image", None, "train", "image", "image", "caption", 1.0),
                DatasetSpec("good", "good/image", None, "train", "image", "image", "caption", 1.0),
            ]
        }
    }
    proc = OmniEmbedProcessor.create_stub(image_size=8, max_length=8)
    with patch("datasets.load_dataset", side_effect=_fake_load_dataset):
        batches = list(
            build_streaming_dataloader(
                registry_or_path=registry,
                processor=proc,
                batch_sizes={"image": 2},
                split="train",
                weights={"image": 1.0},
                max_consecutive_errors=5,
            )
        )
    assert len(batches) == 1
    mod, media, text = batches[0]
    assert mod == "image"
    assert media["pixel_values"].shape == (2, 3, 8, 8)
    assert text["input_ids"].shape == (2, 8)


def test_check_datasets_and_cli_report_ok_and_error(tmp_path: Path, capsys):
    cfg_path = tmp_path / "datasets.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "modality_weights": {"image": 1.0},
                "train": {
                    "image": [
                        {
                            "name": "ok_img",
                            "hf_id": "ok/img",
                            "split": "train",
                            "media_col": "image",
                            "text_col": "caption",
                            "weight": 1.0,
                        },
                        {
                            "name": "bad_img",
                            "hf_id": "bad/img",
                            "split": "train",
                            "media_col": "image",
                            "text_col": "caption",
                            "weight": 1.0,
                        },
                    ]
                },
                "eval": {},
            }
        ),
        encoding="utf-8",
    )

    def _fake_load(hf_id, name=None, split="train", streaming=True, **kwargs):
        if hf_id == "ok/img":
            return [{"image": Image.new("RGB", (8, 8)), "caption": f"c{i}"} for i in range(5)]
        raise OSError("gated repository")

    with patch("datasets.load_dataset", side_effect=_fake_load):
        report = check_datasets(cfg_path, num_probe_samples=3)

    assert report["train/image/ok_img"]["status"] == "ok"
    assert report["train/image/ok_img"]["decoded_samples"] == 3
    assert report["train/image/bad_img"]["status"] == "error"
    assert "gated repository" in report["train/image/bad_img"]["error"]

    with patch("datasets.load_dataset", side_effect=_fake_load):
        exit_code = main(["--config", str(cfg_path), "--num-probe-samples", "2", "--json"])
    assert exit_code == 1
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["train/image/ok_img"]["decoded_samples"] == 2
    assert parsed["train/image/bad_img"]["status"] == "error"
