"""Centralized configuration, hardware portability, seeding, and security helpers."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

VOC_CLASSES: tuple[str, ...] = (
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)
TASK1_CLASSES: tuple[int, ...] = tuple(range(0, 10))
TASK2_CLASSES: tuple[int, ...] = tuple(range(10, 20))
REPLAY_DATASET_NAME = "VOC_T2_Continual"


@dataclass(frozen=True)
class ProjectConfig:
    """Repo-relative paths and default experiment settings."""

    base_dir: Path = Path(__file__).resolve().parent.parent
    seed: int = 42
    device: Optional[str] = None

    @property
    def data_dir(self) -> Path:
        env_dir = os.getenv("DATA_DIR")
        return Path(env_dir).resolve() if env_dir else (self.base_dir / "data")

    @property
    def models_dir(self) -> Path:
        return self.base_dir / "models"

    @property
    def eval_dir(self) -> Path:
        return self.base_dir / "evaluation_results"

    @property
    def checksums_path(self) -> Path:
        return self.models_dir / "checksums.json"

    @property
    def voc_classes(self) -> tuple[str, ...]:
        return VOC_CLASSES


DEFAULT_CONFIG = ProjectConfig()


def resolve_device(preferred: Optional[str] = None) -> str:
    """Select compute device: explicit arg -> DEVICE env -> cuda -> mps -> cpu."""
    candidate = preferred or os.getenv("DEVICE")
    if candidate and candidate.lower() != "auto":
        return candidate

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def clear_device_cache(device: Optional[str] = None) -> None:
    """Clear accelerator cache safely across CUDA, MPS, and CPU."""
    try:
        import torch

        dev = (device or resolve_device()).lower()
        if dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif dev == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass
    gc.collect()


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set explicit seeds across Python, NumPy, and PyTorch when installed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic and hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def compute_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums(checksums_path: str | Path = DEFAULT_CONFIG.checksums_path) -> dict[str, str]:
    """Load expected artifact SHA-256 map if present."""
    path = Path(checksums_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid checksums manifest format in {path}")
    return {str(k): str(v) for k, v in data.items()}


def verify_artifact_sha256(
    artifact_path: str | Path,
    checksums_path: str | Path = DEFAULT_CONFIG.checksums_path,
    base_dir: Path = DEFAULT_CONFIG.base_dir,
    strict: bool = False,
) -> bool:
    """Verify artifact SHA-256 against manifest before deserializing (.pt / .index).

    Raises ValueError on digest mismatch (or missing entry when strict=True).
    Returns True if verified against manifest, False if not listed and strict=False.
    """
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")

    checksums = load_checksums(checksums_path)
    if not checksums:
        if strict:
            raise ValueError(f"Checksums manifest missing or empty: {checksums_path}")
        return False

    try:
        rel_key = path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        rel_key = path.as_posix()

    expected = checksums.get(rel_key) or checksums.get(path.name)
    if expected is None:
        if strict:
            raise ValueError(f"No SHA-256 checksum registered for {rel_key}")
        return False

    actual = compute_sha256(path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 checksum mismatch for {rel_key}: expected {expected}, got {actual}"
        )
    return True


def ensure_path_within_root(target: str | Path, allowed_root: str | Path) -> Path:
    """Resolve target path and verify it stays strictly within allowed_root."""
    resolved_root = Path(allowed_root).resolve()
    resolved_target = Path(target).resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ValueError(
            f"Path traversal blocked: {resolved_target} is outside allowed root {resolved_root}"
        )
    return resolved_target


def safe_link_or_copy(src: Path, dst: Path, allowed_root: Optional[Path] = None) -> None:
    """Safely create a symlink (handling broken symlinks & Windows fallback to copy)."""
    src_resolved = (
        ensure_path_within_root(src, allowed_root) if allowed_root is not None else src.resolve()
    )
    if not src_resolved.exists():
        raise FileNotFoundError(f"Source file not found: {src_resolved}")
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    try:
        os.symlink(src_resolved, dst)
    except OSError:
        shutil.copy2(src_resolved, dst)
