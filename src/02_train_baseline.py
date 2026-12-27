"""
PSEUDOCODE / STEPS:
1. Initialize the training process for Task 1 (Baseline):
    1.1. Resolve compute device (cuda -> mps -> cpu) and set deterministic seeds.
    1.2. Verify base weights SHA-256 integrity before loading yolov8n.pt.
    1.3. Train the model on Task 1 data (data/VOC_T1.yaml).
    1.4. Copy best weights to models/model_t1.pt.
2. Main Entry Point with argparse CLI.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_CONFIG,
    resolve_device,
    set_global_seed,
    verify_artifact_sha256,
)


def train_t1(
    data: str | Path | None = None,
    base_model: str | Path | None = None,
    epochs: int = 5,
    imgsz: int = 640,
    batch: int = 16,
    patience: int = 5,
    workers: int = 0,
    seed: int = DEFAULT_CONFIG.seed,
    device: Optional[str] = None,
    project: str | Path | None = None,
    name: str = "model_t1",
    verify_checksum: bool = True,
) -> Optional[Path]:
    resolved_device = resolve_device(device)
    set_global_seed(seed)

    data_yaml = Path(data) if data is not None else (DEFAULT_CONFIG.data_dir / "VOC_T1.yaml")
    weights_path = Path(base_model) if base_model is not None else (DEFAULT_CONFIG.models_dir / "yolov8n.pt")
    project_dir = Path(project) if project is not None else DEFAULT_CONFIG.models_dir

    print(f"Starting Baseline T1 Training (device={resolved_device}, seed={seed})...")

    if verify_checksum and weights_path.exists():
        verify_artifact_sha256(weights_path)

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(project_dir),
        name=name,
        exist_ok=True,
        patience=patience,
        device=resolved_device,
        workers=workers,
        seed=seed,
        deterministic=True,
    )

    src_path = project_dir / name / "weights" / "best.pt"
    dst_path = project_dir / f"{name}.pt"

    if src_path.exists():
        shutil.copy(src_path, dst_path)
        print(f"Saved T1 model to {dst_path}")
        return dst_path

    print("Error: T1 model weights not found.")
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Baseline Task 1 YOLOv8 model.")
    parser.add_argument("--data", default=None, help="Path to Task 1 dataset YAML")
    parser.add_argument("--base-model", default=None, help="Path to base yolov8n.pt weights")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)
    parser.add_argument("--device", default=None, help="Device override (auto/cpu/cuda/mps)")
    parser.add_argument("--skip-checksum", action="store_true", help="Skip SHA-256 verification")
    args = parser.parse_args()
    train_t1(
        data=args.data,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
        verify_checksum=not args.skip_checksum,
    )
