"""
PSEUDOCODE / STEPS:
1. Initialize the Continual Training Process (Experience Replay):
    1.1. Resolve compute device (cuda -> mps -> cpu) and set deterministic seeds.
    1.2. Generate the Replay Dataset (Task 2 + Task 1 exemplars with merged labels).
    1.3. Verify Task 1 model exists and passes SHA-256 integrity check.
    1.4. Train on the mixed replay dataset and save best weights to models/model_t2_continual.pt.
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
    resolve_device,
    set_global_seed,
    verify_artifact_sha256,
)
from src.utils.custom_dataloader import create_replay_dataset  # noqa: E402


def train_continual(
    t2_yaml: str | Path | None = None,
    t1_weights: str | Path | None = None,
    epochs: int = 5,
    imgsz: int = 640,
    batch: int = 16,
    patience: int = 5,
    workers: int = 0,
    seed: int = DEFAULT_CONFIG.seed,
    device: Optional[str] = None,
    project: str | Path | None = None,
    name: str = "model_t2_continual",
    verify_checksum: bool = True,
) -> Optional[Path]:
    resolved_device = resolve_device(device)
    set_global_seed(seed)

    weights_path = Path(t1_weights) if t1_weights is not None else (DEFAULT_CONFIG.models_dir / "model_t1.pt")
    project_dir = Path(project) if project is not None else DEFAULT_CONFIG.models_dir

    print(f"Starting Continual Training (device={resolved_device}, seed={seed})...")
    dataset_yaml = create_replay_dataset(t2_yaml_path=t2_yaml)

    if not weights_path.exists():
        print(f"Error: {weights_path} not found. Please run 02_train_baseline.py first.")
        return None

    if verify_checksum:
        verify_artifact_sha256(weights_path)

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    model.train(
        data=dataset_yaml,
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
        print(f"Saved Continual model to {dst_path}")
        return dst_path

    print("Error: Continual model weights not found.")
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Continual Task 2 YOLOv8 model with Experience Replay.")
    parser.add_argument("--t2-yaml", default=None, help="Path to Task 2 dataset YAML")
    parser.add_argument("--t1-weights", default=None, help="Path to Task 1 weights")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)
    parser.add_argument("--device", default=None, help="Device override (auto/cpu/cuda/mps)")
    parser.add_argument("--skip-checksum", action="store_true", help="Skip SHA-256 verification")
    args = parser.parse_args()
    train_continual(
        t2_yaml=args.t2_yaml,
        t1_weights=args.t1_weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
        verify_checksum=not args.skip_checksum,
    )
