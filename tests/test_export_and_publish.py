"""Tests for ONNX export, Sentence-Transformers wrapper, HF Hub packager, and Colab notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime as ort
import pytest
import torch
from PIL import Image

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.export_and_publish import (
    export_onnx_encoders,
    package_for_hub,
    publish_to_hub,
    render_model_card,
)
from omni_embed.export_and_publish import main as publish_main
from omni_embed.modeling_omni_embed import OmniEmbedModel
from omni_embed.processing_omni_embed import OmniEmbedProcessor
from omni_embed.st_omni_embed import OmniEmbedSTModule

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_model() -> OmniEmbedModel:
    cfg = OmniEmbedConfig(
        backbone_dim=64,
        embed_dim=1024,
        temporal_layers=1,
        temporal_heads=4,
        default_video_frames=4,
        int8_ranges=[[-0.2] * 1024, [0.2] * 1024],
        init_from_pretrained=False,
        use_tiny_test_backbones=True,
    )
    return OmniEmbedModel(cfg).eval()


def _passing_report() -> dict:
    return {
        "image_text": {
            "1024_float32": {"R@1": 0.80, "R@5": 0.95, "R@10": 0.98, "MRR": 0.86},
            "256_float32": {"R@1": 0.75, "R@5": 0.92, "R@10": 0.96, "MRR": 0.82},
            "1024_binary": {"R@1": 0.72, "R@5": 0.89, "R@10": 0.94, "MRR": 0.79},
            "1024_binary_rescore": {"R@1": 0.78, "R@5": 0.94, "R@10": 0.97, "MRR": 0.85},
        },
        "has_nan": False,
        "roundtrip_ok": True,
    }


def _failing_report() -> dict:
    return {
        "image_text": {
            "1024_float32": {"R@1": 0.50, "R@5": 0.70, "R@10": 0.80, "MRR": 0.60},
            "256_float32": {"R@1": 0.40, "R@5": 0.60, "R@10": 0.70, "MRR": 0.50},
            "1024_binary": {"R@1": 0.30, "R@5": 0.50, "R@10": 0.60, "MRR": 0.40},
            "1024_binary_rescore": {"R@1": 0.42, "R@5": 0.62, "R@10": 0.72, "MRR": 0.52},
        },
        "has_nan": False,
        "roundtrip_ok": True,
    }


def test_export_onnx_all_four_encoders_with_ort_parity(tmp_path: Path):
    model = _tiny_model()
    paths = export_onnx_encoders(model, tmp_path / "onnx", verify_parity=True)
    assert set(paths.keys()) == {"text", "image", "video", "audio"}
    for name, p in paths.items():
        assert p.exists() and p.stat().st_size > 0
        assert p.name == f"{name}_encoder.onnx"

    # Confirm dynamic batch axis works for batch_size=3 across every encoder.
    text_sess = ort.InferenceSession(str(paths["text"]), providers=["CPUExecutionProvider"])
    ids = np.ones((3, 16), dtype=np.int64)
    mask = np.ones((3, 16), dtype=np.int64)
    text_out = text_sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    with torch.no_grad():
        text_ref = model.encode_text(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
    assert text_out.shape == (3, 1024)
    assert np.max(np.abs(text_out - text_ref)) < 1e-4


def test_package_for_hub_contains_required_files_and_model_card(tmp_path: Path):
    model = _tiny_model()
    pkg = package_for_hub(
        model=model,
        output_dir=tmp_path / "hub_pkg",
        benchmark_report={"image_text": {"1024_float32": {"R@1": 0.81, "R@5": 0.95}}},
        dataset_revisions={"image": "lmms-lab/COCO-Caption2017@main"},
        repo_id="kunal0011/omni-embed-v1",
        export_onnx=True,
    )
    py_files = (
        "configuration_omni_embed.py",
        "modeling_omni_embed.py",
        "processing_omni_embed.py",
        "quantization.py",
        "st_omni_embed.py",
    )
    for fname in (
        "config.json",
        "model.safetensors",
        *py_files,
        "modules.json",
        "README.md",
    ):
        assert (pkg / fname).exists(), f"Missing {fname}"

    for py_name in py_files:
        text = (pkg / py_name).read_text(encoding="utf-8")
        assert "from omni_embed." not in text, f"Unrewritten import in {py_name}"

    for enc in ("text", "image", "video", "audio"):
        assert (pkg / "onnx" / f"{enc}_encoder.onnx").exists()

    modules = json.loads((pkg / "modules.json").read_text())
    assert len(modules) >= 1 and "st_omni_embed" in modules[0]["type"]
    readme = (pkg / "README.md").read_text()
    assert "kunal0011/omni-embed-v1" in readme and "apache-2.0" in readme
    assert "lmms-lab/COCO-Caption2017@main" in readme
    assert "AutoModel" in readme and "SentenceTransformer" in readme
    assert "0.81" in readme


def test_render_model_card_includes_frontmatter_and_usage():
    card = render_model_card(
        repo_id="kunal0011/omni-embed-v1",
        benchmark_report=_passing_report(),
        dataset_revisions={
            "image": "lmms-lab/COCO-Caption2017@main",
            "audio": "OpenSound/AudioCaps@main",
        },
    )
    assert card.startswith("---\n")
    assert "license: apache-2.0" in card
    assert "kunal0011/omni-embed-v1" in card
    assert "Matryoshka" in card
    assert "binary" in card.lower() and "int8" in card.lower()
    assert "OpenSound/AudioCaps@main" in card


def test_st_omni_embed_module_all_modalities_and_save_load(tmp_path: Path):
    model = _tiny_model()
    processor = OmniEmbedProcessor.create_stub(
        max_length=16,
        image_size=32,
        sample_rate=48000,
    )
    module = OmniEmbedSTModule(model=model, processor=processor)
    assert set(module.modalities) == {"text", "image", "video", "audio"}
    assert module.get_sentence_embedding_dimension() == 1024

    # Text via tokenize() and forward()
    text_feats = module.tokenize(["hello world", "multimodal search"])
    text_out = module.forward(text_feats)
    assert text_out["sentence_embedding"].shape == (2, 1024)

    # Image via preprocess()
    img = Image.new("RGB", (32, 32), color=(100, 150, 200))
    img_feats = module.preprocess([img], modality="image")
    img_out = module.forward(img_feats)
    assert img_out["sentence_embedding"].shape == (1, 1024)

    # Video via preprocess()
    frames = [Image.new("RGB", (32, 32), color=(i * 40, 10, 20)) for i in range(4)]
    vid_feats = module.preprocess([frames], modality="video", num_frames=4)
    vid_out = module.forward(vid_feats)
    assert vid_out["sentence_embedding"].shape == (1, 1024)

    # Audio via preprocess()
    wav = np.zeros(48000, dtype=np.float32)
    aud_feats = module.preprocess([wav], modality="audio")
    aud_out = module.forward(aud_feats)
    assert aud_out["sentence_embedding"].shape == (1, 1024)

    # Save and reload roundtrip (using stub processor injected on reload for offline test)
    save_dir = tmp_path / "st_mod"
    module.save(str(save_dir))
    assert (save_dir / "config.json").exists()
    assert (save_dir / "model.safetensors").exists()
    reloaded = OmniEmbedSTModule.load(str(save_dir), processor=processor)
    assert reloaded.get_sentence_embedding_dimension() == 1024


def test_publish_to_hub_enforces_release_gates_and_mocks_upload(tmp_path: Path):
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "README.md").write_text("# test\n", encoding="utf-8")

    with patch("omni_embed.export_and_publish.HfApi") as mock_api_cls:
        api = MagicMock()
        mock_api_cls.return_value = api

        # Failing report without force_publish must block upload.
        with pytest.raises(RuntimeError, match="Release gates failed"):
            publish_to_hub(
                package_dir=pkg_dir,
                repo_id="kunal0011/omni-embed-v1",
                private=True,
                benchmark_report=_failing_report(),
                base_image_text_r1=0.81,
                force_publish=False,
            )
        api.upload_folder.assert_not_called()

        # Failing report with force_publish=True proceeds.
        url = publish_to_hub(
            package_dir=pkg_dir,
            repo_id="kunal0011/omni-embed-v1",
            private=True,
            benchmark_report=_failing_report(),
            base_image_text_r1=0.81,
            force_publish=True,
        )
        assert url == "https://huggingface.co/kunal0011/omni-embed-v1"
        api.create_repo.assert_called_once_with(
            repo_id="kunal0011/omni-embed-v1",
            repo_type="model",
            private=True,
            exist_ok=True,
        )
        api.upload_folder.assert_called_once()
        kwargs = api.upload_folder.call_args.kwargs
        assert kwargs["repo_id"] == "kunal0011/omni-embed-v1"
        assert kwargs["folder_path"] == str(pkg_dir)

        # Passing report succeeds.
        api.reset_mock()
        publish_to_hub(
            package_dir=pkg_dir,
            repo_id="kunal0011/omni-embed-v1",
            benchmark_report=_passing_report(),
            base_image_text_r1=0.81,
        )
        api.upload_folder.assert_called_once()


def test_publish_cli_skip_upload_packages_model(tmp_path: Path):
    model = _tiny_model()
    model_dir = tmp_path / "ckpt"
    model.save_pretrained(model_dir)
    report_path = tmp_path / "eval_report.json"
    report_path.write_text(json.dumps(_passing_report()), encoding="utf-8")
    pkg_dir = tmp_path / "out_pkg"

    rc = publish_main(
        [
            "--model-dir",
            str(model_dir),
            "--package-dir",
            str(pkg_dir),
            "--repo-id",
            "kunal0011/omni-embed-v1",
            "--benchmark-report",
            str(report_path),
            "--datasets-config",
            str(REPO_ROOT / "configs" / "datasets.yaml"),
            "--skip-upload",
        ]
    )
    assert rc == 0
    assert (pkg_dir / "README.md").exists()
    assert (pkg_dir / "modules.json").exists()
    assert (pkg_dir / "onnx" / "text_encoder.onnx").exists()


@pytest.mark.parametrize(
    "nb_name,expected_markers",
    [
        (
            "01_train_stage1.ipynb",
            ["stage1_a100_80gb.yaml", "stage1_a100_40gb.yaml", "omni-embed-check-data", "omni-embed-train"],
        ),
        (
            "02_train_stage2_qat.ipynb",
            ["stage2_qat_a100.yaml", "init_checkpoint", "omni-embed-train"],
        ),
        (
            "03_evaluate_and_publish.ipynb",
            ["omni-embed-eval", "omni-embed-publish", "kunal0011/omni-embed-v1", "calibrate-int8"],
        ),
    ],
)
def test_colab_notebooks_are_valid_nbformat4(nb_name: str, expected_markers: list[str]):
    nb_path = REPO_ROOT / "notebooks" / nb_name
    assert nb_path.exists(), f"Missing notebook {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 4
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            assert "outputs" in cell and "execution_count" in cell

    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "kunal0011/omni-embed" in joined
    assert "google.colab" in joined and "userdata" in joined
    assert "HF_TOKEN" in joined and "GITHUB_TOKEN" in joined
    assert "drive.mount" in joined
    for marker in expected_markers:
        assert marker in joined, f"Expected {marker!r} in {nb_name}"


def test_sentence_transformer_loads_packaged_dir_and_encodes(tmp_path: Path):
    from sentence_transformers import SentenceTransformer

    model = _tiny_model()
    processor = OmniEmbedProcessor.create_stub(image_size=32, max_length=16, sample_rate=48000)
    pkg = package_for_hub(
        model=model,
        output_dir=tmp_path / "st_hub_pkg",
        benchmark_report=_passing_report(),
        dataset_revisions={"image": "lmms-lab/COCO-Caption2017@main"},
        repo_id="kunal0011/omni-embed-v1",
        processor=processor,
        export_onnx=False,
    )
    assert (pkg / "omni_embed_processor_config.json").exists()

    st_model = SentenceTransformer(str(pkg), trust_remote_code=True)
    emb = st_model.encode(["hello world"])
    assert emb.shape == (1, 1024)
    assert np.all(np.isfinite(emb))


def test_publish_to_hub_requires_report_and_baseline_unless_forced(tmp_path: Path):
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "README.md").write_text("# test\n", encoding="utf-8")

    with patch("omni_embed.export_and_publish.HfApi") as mock_api_cls:
        api = MagicMock()
        mock_api_cls.return_value = api

        with pytest.raises(RuntimeError, match="required"):
            publish_to_hub(
                package_dir=pkg_dir,
                repo_id="kunal0011/omni-embed-v1",
                benchmark_report=None,
                base_image_text_r1=0.81,
                force_publish=False,
            )
        with pytest.raises(RuntimeError, match="required"):
            publish_to_hub(
                package_dir=pkg_dir,
                repo_id="kunal0011/omni-embed-v1",
                benchmark_report=_passing_report(),
                base_image_text_r1=None,
                force_publish=False,
            )
        api.upload_folder.assert_not_called()

        url = publish_to_hub(
            package_dir=pkg_dir,
            repo_id="kunal0011/omni-embed-v1",
            benchmark_report=None,
            base_image_text_r1=None,
            force_publish=True,
        )
        assert url == "https://huggingface.co/kunal0011/omni-embed-v1"
        api.upload_folder.assert_called_once()


def test_publish_cli_missing_report_raises_and_writes_processor_cfg(tmp_path: Path):
    model = _tiny_model()
    model_dir = tmp_path / "ckpt_no_proc"
    model.save_pretrained(model_dir)
    pkg_dir = tmp_path / "out_pkg_proc"

    # Non-existent --benchmark-report must raise FileNotFoundError.
    with pytest.raises(FileNotFoundError, match="Benchmark report not found"):
        publish_main(
            [
                "--model-dir",
                str(model_dir),
                "--package-dir",
                str(pkg_dir),
                "--benchmark-report",
                str(tmp_path / "does_not_exist.json"),
                "--skip-upload",
            ]
        )

    # Even when --model-dir has no processor config, packaging still writes one.
    rc = publish_main(
        [
            "--model-dir",
            str(model_dir),
            "--package-dir",
            str(pkg_dir),
            "--no-onnx",
            "--skip-upload",
        ]
    )
    assert rc == 0
    assert (pkg_dir / "omni_embed_processor_config.json").exists()


def test_st_module_load_forwards_hub_kwargs_and_handles_st_kwargs(tmp_path: Path):
    model = _tiny_model()
    processor = OmniEmbedProcessor.create_stub(image_size=32, max_length=16, sample_rate=48000)
    save_dir = tmp_path / "st_mod_kwargs"
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)

    with patch(
        "omni_embed.st_omni_embed.OmniEmbedProcessor.from_pretrained",
        wraps=OmniEmbedProcessor.from_pretrained,
    ) as spy_proc:
        loaded = OmniEmbedSTModule.load(
            str(save_dir),
            token="hf_secret_dummy",
            cache_folder="/tmp/hf_cache_dummy",
            revision="v1.0",
            local_files_only=True,
            model_kwargs={"torch_dtype": torch.float32},
            processor_kwargs={},
            config_kwargs={},
            backend="torch",
            init_defaults={"ignored": True},
        )
        assert loaded.get_sentence_embedding_dimension() == 1024
        spy_proc.assert_called_once()
        call_kwargs = spy_proc.call_args.kwargs
        assert call_kwargs["token"] == "hf_secret_dummy"
        assert call_kwargs["cache_dir"] == "/tmp/hf_cache_dummy"
        assert call_kwargs["revision"] == "v1.0"
        assert call_kwargs["local_files_only"] is True


def test_processor_from_pretrained_downloads_config_from_private_hub_repo(tmp_path: Path):
    cfg_file = tmp_path / "omni_embed_processor_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "is_stub": True,
                "image_size": 32,
                "max_length": 16,
                "audio_sample_rate": 48000,
                "max_audio_seconds": 10.0,
            }
        ),
        encoding="utf-8",
    )
    with patch("huggingface_hub.hf_hub_download", return_value=str(cfg_file)) as mock_dl:
        proc = OmniEmbedProcessor.from_pretrained(
            "kunal0011/omni-embed-v1",
            token="hf_tok",
            cache_dir="/tmp/cache",
            revision="rev1",
            local_files_only=True,
        )
        assert proc.is_stub is True
        mock_dl.assert_called_once_with(
            repo_id="kunal0011/omni-embed-v1",
            filename="omni_embed_processor_config.json",
            token="hf_tok",
            cache_dir="/tmp/cache",
            revision="rev1",
            local_files_only=True,
        )


def test_trainer_save_final_model_saves_processor_config(tmp_path: Path):
    from omni_embed.trainer import OmniEmbedTrainer, TrainConfig

    model = _tiny_model()
    processor = OmniEmbedProcessor.create_stub(image_size=32, max_length=16, sample_rate=48000)
    cfg = TrainConfig(
        stage=1,
        max_steps=1,
        checkpoint_dir=str(tmp_path / "ckpt"),
        use_tiny_test_backbones=True,
    )
    trainer = OmniEmbedTrainer(model=model, config=cfg, batcher=iter([]))
    out_dir = trainer.save_final_model(processor=processor)
    assert (out_dir / "config.json").exists()
    assert (out_dir / "model.safetensors").exists()
    assert (out_dir / "omni_embed_processor_config.json").exists()


def test_eval_and_publish_notebook_guards_report_and_documents_npz():
    nb = json.loads((REPO_ROOT / "notebooks" / "03_evaluate_and_publish.ipynb").read_text("utf-8"))
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "assert EVAL_REPORT.exists()" in joined
    assert "queries_f32" in joined and "corpus_f32" in joined and "calibration_f32" in joined


@pytest.mark.parametrize(
    "nb_name",
    [
        "01_train_stage1.ipynb",
        "02_train_stage2_qat.ipynb",
        "03_evaluate_and_publish.ipynb",
    ],
)
def test_colab_notebooks_use_git_askpass_not_token_in_url(nb_name: str):
    nb = json.loads((REPO_ROOT / "notebooks" / nb_name).read_text("utf-8"))
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "{GITHUB_TOKEN}@github.com" not in joined
    assert "GIT_ASKPASS" in joined
    assert "GIT_TERMINAL_PROMPT" in joined
    assert "0o700" in joined
    assert "finally:" in joined
    assert "https://github.com/kunal0011/omni-embed.git" in joined
