"""
PSEUDOCODE / STEPS:
1. Define 'FaissManager' Class:
   - Manages the Vector Database (FAISS) for storing content-addressable memory (Exemplars).
   - 1.1. Initialization (__init__):
          - Define paths for the index file and the metadata map.
          - Support overwrite=True for idempotent clean rebuilds during herding.
          - Verify SHA-256 integrity and index/map consistency when loading existing files.
   - 1.2. add_vectors:
          - Validate shape, dim, and C-contiguous float32 layout.
          - Add vectors to FAISS index and store metadata in mapping.
   - 1.3. save:
          - Create parent dirs and persist index + JSON map atomically.
   - 1.4. get_all_exemplars:
          - Retrieve the full list of stored metadata items (used for Replay).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.config import DEFAULT_CONFIG, verify_artifact_sha256


class FaissManager:
    def __init__(
        self,
        index_path: str | Path | None = None,
        map_path: str | Path | None = None,
        dim: int = 256,
        overwrite: bool = False,
        verify_checksum: bool = True,
    ):
        import faiss

        self._faiss = faiss
        self.index_path = Path(index_path) if index_path is not None else (DEFAULT_CONFIG.data_dir / "memory.index")
        self.map_path = Path(map_path) if map_path is not None else (DEFAULT_CONFIG.data_dir / "memory_map.json")
        self.dim = dim

        if not overwrite and self.index_path.exists():
            if not self.map_path.exists():
                raise FileNotFoundError(
                    f"FAISS index exists at {self.index_path} but metadata map is missing at {self.map_path}"
                )
            if verify_checksum:
                verify_artifact_sha256(self.index_path)
            print(f"Loading Faiss index from {self.index_path}")
            self.index = faiss.read_index(str(self.index_path))
            if self.index.d != self.dim:
                raise ValueError(
                    f"Loaded FAISS index dimension ({self.index.d}) does not match expected dim ({self.dim})"
                )
            with self.map_path.open("r", encoding="utf-8") as f:
                self.mapping: dict[int, dict[str, Any]] = {int(k): v for k, v in json.load(f).items()}
        else:
            print("Creating new Faiss index")
            self.index = faiss.IndexFlatL2(self.dim)
            self.mapping = {}

    def add_vectors(self, vectors: np.ndarray, metadata_list: list[dict[str, Any]]) -> None:
        """Add float32 (N, dim) vectors and matching metadata dicts."""
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.size == 0 and len(metadata_list) == 0:
            return
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"Expected vectors of shape (N, {self.dim}), got {arr.shape}")
        if arr.shape[0] != len(metadata_list):
            raise ValueError("Vectors and metadata must have same length")

        start_id = self.index.ntotal
        self.index.add(arr)

        for i, meta in enumerate(metadata_list):
            self.mapping[start_id + i] = meta

    def save(self) -> None:
        """Atomically persist FAISS index and metadata JSON, creating parent directories."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.map_path.parent.mkdir(parents=True, exist_ok=True)

        tmp_idx: Path | None = None
        tmp_map: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.index_path.parent,
                prefix=f".{self.index_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as f_idx:
                tmp_idx = Path(f_idx.name)
            self._faiss.write_index(self.index, str(tmp_idx))
            os.replace(tmp_idx, self.index_path)

            serialized_map = json.dumps(self.mapping)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.map_path.parent,
                prefix=f".{self.map_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as f_map:
                tmp_map = Path(f_map.name)
                f_map.write(serialized_map)
                f_map.flush()
                os.fsync(f_map.fileno())
            os.replace(tmp_map, self.map_path)
        except Exception:
            if tmp_idx is not None and tmp_idx.exists():
                tmp_idx.unlink(missing_ok=True)
            if tmp_map is not None and tmp_map.exists():
                tmp_map.unlink(missing_ok=True)
            raise

        print(f"Saved index with {self.index.ntotal} vectors.")

    def get_all_exemplars(self) -> list[dict[str, Any]]:
        return list(self.mapping.values())
