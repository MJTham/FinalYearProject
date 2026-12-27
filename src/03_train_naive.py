"""
PSEUDOCODE / STEPS:
1. Initialize the training process for Task 2 (Naive approach):
    1.1. Resolve compute device (cuda -> mps -> cpu) and set deterministic seeds.
    1.2. Verify prior Task 1 model exists and passes SHA-256 integrity check.
    1.3. Attach device-agnostic epoch-end cache cleanup callback (CUDA/MPS/CPU).
    1.4. Resume from checkpoint ONLY when --resume is explicitly passed (with consistent batch & device).
    1.5. Otherwise start fresh training on Task 2 data (data/VOC_T2.yaml).
    1.6. Copy best weights to models/model_t2_naive.pt.
2. Main Entry Point with argparse CLI.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_CONFIG,
    clear_device_cache,
    resolve_device,
    set_global_seed,
    verify_artifact_sha256,
)


def train_naive(
    data: str | Path | None = None,
    t1_weights: str | Path | None = None,
    epochs: int = 5,
    imgsz: int = 640,
    batch: int = 16,
    patience: int = 5,
    workers: int = 0,
    seed: int = DEFAULT_CONFIG.seed,
    device: Optional[str] = None,
    resume: bool = False,
    project: str | Path | None = None,
    name: str = "model_t2_naive",
    verify_checksum: bool = True,
) -> Optional[Path]:
    resolved_device = resolve_device(device)
    set_global_seed(seed)

    data_yaml = Path(data) if data is not None else (DEFAULT_CONFIG.data_dir / "VOC_T2.yaml")
    weights_path = Path(t1_weights) if t1_weights is not None else (DEFAULT_CONFIG.models_dir / "model_t1.pt")
    project_dir = Path(project) if project is not None else DEFAULT_CONFIG.models_dir

    print(f"Starting Naive T2 Training (device={resolved_device}, seed={seed})...")

    if not weights_path.exists():
        print(f"Error: {weights_path} not found. Run 02_train_baseline.py first.")
        return None

    from ultralytics import YOLO

    def on_train_epoch_end(trainer):
        clear_device_cache(resolved_device)

    checkpoint_path = project_dir / name / "weights" / "last.pt"
    if resume and checkpoint_path.exists():
        print(f"Resuming training from {checkpoint_path} (batch={batch}, device={resolved_device})...")
        model = YOLO(str(checkpoint_path))
        model.add_callback("on_train_epoch_end", on_train_epoch_end)
        model.train(resume=True, batch=batch, device=resolved_device)
    else:
        if verify_checksum:
            verify_artifact_sha256(weights_path)
        model = YOLO(str(weights_path))
        model.add_callback("on_train_epoch_end", on_train_epoch_end)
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
        print(f"Saved Naive T2 model to {dst_path}")
        return dst_path

    print("Error: Naive T2 model weights not found.")
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Naive Task 2 YOLOv8 model.")
    parser.add_argument("--data", default=None, help="Path to Task 2 dataset YAML")
    parser.add_argument("--t1-weights", default=None, help="Path to Task 1 weights")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)
    parser.add_argument("--device", default=None, help="Device override (auto/cpu/cuda/mps)")
    parser.add_argument("--resume", action="store_true", help="Explicitly resume from last.pt")
    parser.add_argument("--skip-checksum", action="store_true", help="Skip SHA-256 verification")
    args = parser.parse_args()
    train_naive(
        data=args.data,
        t1_weights=args.t1_weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
        resume=args.resume,
        verify_checksum=not args.skip_checksum,
    )
