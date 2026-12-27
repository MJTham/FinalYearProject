"""Unit tests for ML herding determinism, bounding-box conversion, and YAML portability."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(script_name: str):
    path = REPO_ROOT / "src" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_xywhn2xyxy_conversion():
    mod = _load_script("04_herding.py")
    assert mod.xywhn2xyxy(0.5, 0.5, 0.5, 0.5, 100, 200) == [25, 50, 75, 150]


def test_herding_selection_is_deterministic_and_bounded():
    mod = _load_script("04_herding.py")
    rng = np.random.default_rng(42)
    feats = rng.normal(size=(20, 16)).astype(np.float32)

    sel1 = mod.select_herding_indices(feats, target_k=5)
    sel2 = mod.select_herding_indices(feats, target_k=5)
    assert sel1 == sel2
    assert len(sel1) == 5
    assert len(set(sel1)) == 5


def test_dataset_yamls_have_no_os_specific_paths_and_valid_schema():
    forbidden = ("/Users/", "C:\\", "/Volumes/", "VOC_T2_Replay")
    for yaml_path in sorted((REPO_ROOT / "data").glob("*.yaml")):
        raw = yaml_path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in raw, f"{yaml_path.name} contains forbidden token '{token}'"
        cfg = yaml.safe_load(raw)
        for key in ("path", "train", "val", "nc", "names"):
            assert key in cfg, f"{yaml_path.name} missing key '{key}'"
        assert cfg["nc"] == len(cfg["names"]) == 20


def test_no_hardcoded_mps_in_training_scripts():
    for name in ("02_train_baseline.py", "03_train_naive.py", "05_train_continual.py"):
        content = (REPO_ROOT / "src" / name).read_text(encoding="utf-8")
        assert "device='mps'" not in content
        assert 'device="mps"' not in content
