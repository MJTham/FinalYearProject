"""Unit tests for config, data preparation, evaluation, and replay dataloader."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from src.config import (
    DEFAULT_CONFIG,
    compute_sha256,
    ensure_path_within_root,
    resolve_device,
    verify_artifact_sha256,
)
from src.utils.custom_dataloader import create_replay_dataset


def _load_script(script_name: str):
    path = Path(__file__).resolve().parent.parent / "src" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_resolve_device_respects_explicit_and_env(monkeypatch):
    monkeypatch.setenv("DEVICE", "cpu")
    assert resolve_device() == "cpu"
    assert resolve_device("cuda:0") == "cuda:0"


def test_sha256_verification_accepts_committed_artifacts_and_rejects_tamper(tmp_path):
    # Committed models/yolov8n.pt matches models/checksums.json
    assert verify_artifact_sha256(DEFAULT_CONFIG.models_dir / "yolov8n.pt", strict=True) is True

    # Tampered file raises ValueError
    artifact = tmp_path / "fake.pt"
    artifact.write_bytes(b"original-bytes")
    manifest = tmp_path / "checksums.json"
    manifest.write_text(json.dumps({"fake.pt": compute_sha256(artifact)}), encoding="utf-8")
    assert verify_artifact_sha256(artifact, checksums_path=manifest, base_dir=tmp_path, strict=True) is True

    artifact.write_bytes(b"tampered-bytes")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        verify_artifact_sha256(artifact, checksums_path=manifest, base_dir=tmp_path, strict=True)


def test_ensure_path_within_root_blocks_traversal(tmp_path):
    allowed = tmp_path / "data"
    allowed.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    with pytest.raises(ValueError, match="Path traversal blocked"):
        ensure_path_within_root(outside, allowed)


def test_01_prepare_data_splits_and_detects_leakage(tmp_path):
    mod = _load_script("01_prepare_data.py")
    src_voc = tmp_path / "VOC"
    for split in ("train", "valid"):
        (src_voc / split / "images").mkdir(parents=True)
        (src_voc / split / "labels").mkdir(parents=True)

    (src_voc / "train" / "images" / "img1.jpg").write_bytes(b"jpg")
    (src_voc / "train" / "labels" / "img1.txt").write_text("0 0.5 0.5 0.2 0.2\n14 0.5 0.5 0.2 0.2\n")
    (src_voc / "valid" / "images" / "img2.jpg").write_bytes(b"jpg")
    (src_voc / "valid" / "labels" / "img2.txt").write_text("1 0.5 0.5 0.2 0.2\n")

    t1 = tmp_path / "VOC_T1"
    t2 = tmp_path / "VOC_T2"
    train_stems = mod.process_dataset("train", src_voc, t1, t2, allowed_root=src_voc)
    val_stems = mod.process_dataset("valid", src_voc, t1, t2, allowed_root=src_voc)

    assert train_stems == {"img1"}
    assert val_stems == {"img2"}
    assert (t1 / "train" / "labels" / "img1.txt").read_text().strip() == "0 0.5 0.5 0.2 0.2"
    assert (t2 / "train" / "labels" / "img1.txt").read_text().strip() == "14 0.5 0.5 0.2 0.2"

    # Leakage detection when same stem appears in both train and valid
    (src_voc / "valid" / "images" / "img1.jpg").write_bytes(b"jpg")
    (src_voc / "valid" / "labels" / "img1.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    with pytest.raises(ValueError, match="Data leakage detected"):
        mod.main(data_dir=tmp_path)


def test_06_evaluate_handles_missing_models_and_writes_atomic_json(tmp_path):
    mod = _load_script("06_evaluate.py")
    out_file = tmp_path / "nested" / "metrics.json"

    fake_scores = {
        "t1_on_t1": {"map50": 0.65, "map50-95": 0.44, "precision": 0.68, "recall": 0.60},
        "naive_on_t1": {"map50": 0.15, "map50-95": 0.07, "precision": 0.25, "recall": 0.02},
        "naive_on_t2": {"map50": 0.64, "map50-95": 0.45, "precision": 0.66, "recall": 0.61},
    }

    # Continual model absent -> should NOT raise TypeError
    results = mod.run_evaluation(
        evaluator=lambda mp, tn, dy: fake_scores[tn],
        out_file=out_file,
        path_exists=lambda p: "continual" not in p,
    )
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["Baseline"]["T2_Eval"] is None
    assert loaded["Naive"]["Forgetting"] == pytest.approx(0.50)
    assert loaded["Continual"]["T1_Eval"]["map50"] == 0.0
    assert results == loaded

    # Missing model raises explicit FileNotFoundError
    with pytest.raises(FileNotFoundError):
        mod.evaluate_model(tmp_path / "missing.pt", "x", "data/VOC_T1.yaml")


def test_custom_dataloader_merges_shared_t1_t2_labels_and_fixes_yaml(tmp_path):
    # Create synthetic VOC_T1 and VOC_T2 inside tmp_path
    t1_img_dir = tmp_path / "VOC_T1" / "train" / "images"
    t1_lbl_dir = tmp_path / "VOC_T1" / "train" / "labels"
    t2_img_dir = tmp_path / "VOC_T2" / "train" / "images"
    t2_lbl_dir = tmp_path / "VOC_T2" / "train" / "labels"
    t2_val_dir = tmp_path / "VOC_T2" / "valid" / "images"
    for d in (t1_img_dir, t1_lbl_dir, t2_img_dir, t2_lbl_dir, t2_val_dir):
        d.mkdir(parents=True)

    # Shared image present in both T1 exemplar and T2 train
    (t1_img_dir / "shared.jpg").write_bytes(b"img")
    (t1_lbl_dir / "shared.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (t2_img_dir / "shared.jpg").write_bytes(b"img")
    (t2_lbl_dir / "shared.txt").write_text("14 0.3 0.3 0.1 0.1\n")

    t2_yaml = tmp_path / "VOC_T2.yaml"
    t2_yaml.write_text(
        yaml.dump(
            {
                "path": str(tmp_path / "VOC_T2"),
                "train": "train/images",
                "val": "valid/images",
                "nc": 20,
                "names": [f"c{i}" for i in range(20)],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "VOC_T2_Continual"
    yaml_out = create_replay_dataset(
        t2_yaml_path=t2_yaml,
        output_dir=out_dir,
        exemplars=[{"path": str(t1_img_dir / "shared.jpg"), "cls": 0, "box": [0, 0, 10, 10]}],
        allowed_root=tmp_path,
    )

    merged = (out_dir / "train" / "labels" / "shared.txt").read_text(encoding="utf-8").splitlines()
    assert merged == ["0 0.5 0.5 0.2 0.2", "14 0.3 0.3 0.1 0.1"]

    cfg = yaml.safe_load(Path(yaml_out).read_text(encoding="utf-8"))
    assert cfg["train"] == "VOC_T2_Continual/train/images"
    assert "VOC_T2_Replay" not in cfg["train"]

    # Leakage check: exemplar stem also in valid split raises ValueError
    (t2_val_dir / "shared.jpg").write_bytes(b"img")
    with pytest.raises(ValueError, match="Data leakage detected"):
        create_replay_dataset(
            t2_yaml_path=t2_yaml,
            output_dir=out_dir,
            exemplars=[{"path": str(t1_img_dir / "shared.jpg"), "cls": 0, "box": [0, 0, 10, 10]}],
            allowed_root=tmp_path,
        )
