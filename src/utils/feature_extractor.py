"""
PSEUDOCODE / STEPS:
1. Define 'FeatureExtractor' Class:
   - Wrapper around YOLOv8 model to extract intermediate layer features.
   - Verify checkpoint SHA-256 before loading; resolve compute device via src.config.
   - Support context manager (__enter__/__exit__) so forward hooks are always cleaned up.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src.config import resolve_device, verify_artifact_sha256


class FeatureExtractor:
    def __init__(
        self,
        model_path: str | Path,
        layer_index: int = 9,
        device: Optional[str] = None,
        imgsz: int = 224,
        verify_checksum: bool = True,
    ):
        from ultralytics import YOLO

        model_file = Path(model_path)
        if verify_checksum and model_file.exists():
            verify_artifact_sha256(model_file)

        self.model = YOLO(str(model_file))
        self.layer_index = layer_index
        self.device = resolve_device(device)
        self.imgsz = imgsz
        self.features = []
        self.hook_handle = None
        self._register_hook()

    def __enter__(self) -> "FeatureExtractor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _register_hook(self) -> None:
        try:
            target_layer = self.model.model.model[self.layer_index]
            self.hook_handle = target_layer.register_forward_hook(self._hook_fn)
            print(f"Hook registered on layer {self.layer_index}: {target_layer}")
        except Exception as e:
            print(f"Error registering hook: {e}")

    def _hook_fn(self, module, input, output) -> None:
        self.features.append(output)

    def extract_batch(self, images) -> np.ndarray:
        import torch

        self.features = []
        self.model.predict(images, verbose=False, imgsz=self.imgsz, device=self.device)

        batch_features = []
        for feat_map in self.features:
            pooled = torch.mean(feat_map, dim=[2, 3]).cpu().numpy()
            batch_features.append(pooled)

        if batch_features:
            return np.vstack(batch_features)
        return np.array([])

    def extract_one(self, img_path: str | Path, box) -> Optional[np.ndarray]:
        import cv2
        import torch

        img = cv2.imread(str(img_path))
        if img is None:
            return None
        x1, y1, x2, y2 = map(int, box)

        h, w = img.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = img[y1:y2, x1:x2]

        self.features = []
        self.model.predict(crop, verbose=False, imgsz=self.imgsz, device=self.device)

        if not self.features:
            return None

        feat_map = self.features[0]
        feat_vec = torch.mean(feat_map, dim=[2, 3]).squeeze().cpu().numpy()
        return feat_vec

    def close(self) -> None:
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
