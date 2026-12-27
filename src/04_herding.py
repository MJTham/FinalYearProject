"""
PSEUDOCODE / STEPS:
1. Define Helper Function 'xywhn2xyxy':
   - Convert normalized bounding box format (x,y,w,h) to pixel coordinates (x1,y1,x2,y2).
2. Define Main Process 'run_herding':
   - Resolve device and set global deterministic seeds.
   - Initialize FeatureExtractor (with SHA-256 check) and FaissManager(overwrite=True) for idempotent rebuilds.
   - Stage 1: Scan Task 1 labels in sorted deterministic order.
   - Stage 2: Extract Global Average Pooled SPPF features on object crops.
   - Stage 3: Run iCaRL herding per class and persist clean FAISS index + metadata map.
3. Main Entry Point with argparse CLI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_CONFIG,
    TASK1_CLASSES,
    resolve_device,
    set_global_seed,
)


def xywhn2xyxy(x: float, y: float, w: float, h: float, W: int, H: int) -> list[int]:
    x1 = int((x - w / 2) * W)
    y1 = int((y - h / 2) * H)
    x2 = int((x + w / 2) * W)
    y2 = int((y + h / 2) * H)
    return [x1, y1, x2, y2]


def select_herding_indices(feats: np.ndarray, target_k: int) -> list[int]:
    """Deterministically select up to target_k exemplar indices approximating the class mean."""
    n_samples = len(feats)
    if n_samples == 0 or target_k <= 0:
        return []

    mu = np.mean(feats, axis=0)
    mu_norm = np.linalg.norm(mu)
    if mu_norm > 0:
        mu = mu / mu_norm

    feats_norm = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)

    selected_indices: list[int] = []
    selected_sum = np.zeros_like(mu)
    k_limit = min(target_k, n_samples)
    available = np.ones(n_samples, dtype=bool)

    for k in range(k_limit):
        target = (k + 1) * mu - selected_sum
        avail_indices = np.where(available)[0]
        if len(avail_indices) == 0:
            break
        cands = feats_norm[avail_indices]
        dists = np.linalg.norm(cands - target, axis=1)
        best_idx = int(avail_indices[int(np.argmin(dists))])
        selected_indices.append(best_idx)
        selected_sum += feats_norm[best_idx]
        available[best_idx] = False

    return selected_indices


def run_herding(
    model_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    img_dir: str | Path | None = None,
    k_total: int = 2000,
    seed: int = DEFAULT_CONFIG.seed,
    device: Optional[str] = None,
    verify_checksum: bool = True,
) -> None:
    import cv2
    from src.utils.faiss_manager import FaissManager
    from src.utils.feature_extractor import FeatureExtractor

    set_global_seed(seed)
    resolved_device = resolve_device(device)

    model_file = Path(model_path) if model_path is not None else (DEFAULT_CONFIG.models_dir / "model_t1.pt")
    labels_dir = Path(data_dir) if data_dir is not None else (DEFAULT_CONFIG.data_dir / "VOC_T1" / "train" / "labels")
    images_dir = Path(img_dir) if img_dir is not None else (DEFAULT_CONFIG.data_dir / "VOC_T1" / "train" / "images")
    classes = list(TASK1_CLASSES)
    exemplars_per_class = k_total // len(classes)

    if not model_file.exists():
        print(f"Model T1 not found at {model_file}. Please train it first.")
        return

    print(f"Initializing Feature Extractor (device={resolved_device})...")
    extractor = FeatureExtractor(model_file, device=resolved_device, verify_checksum=verify_checksum)
    # Idempotent clean rebuild prevents duplicate exemplar appends on re-run
    manager = FaissManager(overwrite=True, verify_checksum=verify_checksum)

    print("Scanning dataset...")
    image_objects: dict[str, list[tuple[int, list[float]]]] = {}

    for lf in tqdm(sorted(labels_dir.glob("*.txt"))):
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            cand = images_dir / f"{lf.stem}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue

        with lf.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        objs: list[tuple[int, list[float]]] = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            if cls_id in classes:
                box_norm = list(map(float, parts[1:5]))
                objs.append((cls_id, box_norm))

        if objs:
            try:
                rel_img = img_path.resolve().relative_to(DEFAULT_CONFIG.base_dir.resolve()).as_posix()
            except ValueError:
                rel_img = str(img_path)
            image_objects[rel_img] = objs

    print("Extracting features...")
    class_data: dict[int, dict[str, list]] = {c: {"feats": [], "meta": []} for c in classes}

    for rel_img_path, objs in tqdm(image_objects.items()):
        full_img_path = (
            Path(rel_img_path)
            if Path(rel_img_path).is_absolute()
            else (DEFAULT_CONFIG.base_dir / rel_img_path)
        )
        img = cv2.imread(str(full_img_path))
        if img is None:
            continue
        H, W = img.shape[:2]

        crops = []
        valid_indices = []
        for i, (cls_id, box_norm) in enumerate(objs):
            x1, y1, x2, y2 = xywhn2xyxy(*box_norm, W, H)
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(W, x2)
            y2 = min(H, y2)
            if x2 > x1 and y2 > y1:
                crops.append(img[y1:y2, x1:x2])
                valid_indices.append(i)

        if not crops:
            continue

        feats = extractor.extract_batch(crops)
        for k, idx in enumerate(valid_indices):
            cls_id, box_norm = objs[idx]
            box_pixel = xywhn2xyxy(*box_norm, W, H)
            if k < len(feats):
                class_data[cls_id]["feats"].append(feats[k])
                class_data[cls_id]["meta"].append(
                    {"path": rel_img_path, "cls": cls_id, "box": box_pixel}
                )

    extractor.close()

    print("Performing Herding...")
    for cls_id in classes:
        feats = np.array(class_data[cls_id]["feats"])
        metas = class_data[cls_id]["meta"]
        if len(feats) == 0:
            print(f"Warning: No objects found for class {cls_id}")
            continue

        print(f"Class {cls_id}: {len(feats)} candidates. Selecting {exemplars_per_class}...")
        selected_indices = select_herding_indices(feats, exemplars_per_class)
        selected_feats = feats[selected_indices]
        selected_metas = [metas[i] for i in selected_indices]
        manager.add_vectors(selected_feats, selected_metas)

    manager.save()
    print("Herding complete. Memory populated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run iCaRL herding to build FAISS exemplar memory.")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--img-dir", default=None)
    parser.add_argument("--k-total", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-checksum", action="store_true")
    args = parser.parse_args()
    run_herding(
        model_path=args.model_path,
        data_dir=args.data_dir,
        img_dir=args.img_dir,
        k_total=args.k_total,
        seed=args.seed,
        device=args.device,
        verify_checksum=not args.skip_checksum,
    )
