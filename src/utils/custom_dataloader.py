"""
PSEUDOCODE / STEPS:
1. Define 'create_replay_dataset' Function:
   - Configures and creates a new dataset combining Task 2 data with Task 1 exemplars.
   - Pass 1 (Backend / Security):
     - Resolve paths portably relative to repo root; enforce is_relative_to() confinement.
     - Accept injectable FaissManager / exemplars list for testing.
     - Handle broken symlinks and clean rebuilds; fix YAML 'train' key to match output_dir.name.
   - Pass 2 (ML / Data Integrity):
     - Sort globs deterministically.
     - Merge T1 + T2 label lines (deduplicated, sorted) for images present in both Task 2 and Task 1 exemplars.
     - Verify zero leakage between replay exemplars and validation split.
2. Main Entry Point.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import yaml
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_CONFIG,
    REPLAY_DATASET_NAME,
    ensure_path_within_root,
    safe_link_or_copy,
)


def _read_label_lines(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def create_replay_dataset(
    t2_yaml_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    faiss_manager: Optional[Any] = None,
    exemplars: Optional[list[dict[str, Any]]] = None,
    allowed_root: Optional[Path] = None,
    clean: bool = True,
) -> str:
    """Create the combined Task 2 + Task 1 Exemplar replay dataset and portable YAML."""
    print("Creating Replay Dataset...")

    base_dir = DEFAULT_CONFIG.base_dir
    data_dir = DEFAULT_CONFIG.data_dir
    root_guard = Path(allowed_root).resolve() if allowed_root is not None else data_dir.resolve()

    yaml_in = Path(t2_yaml_path) if t2_yaml_path is not None else (data_dir / "VOC_T2.yaml")
    if not yaml_in.exists():
        raise FileNotFoundError(f"Task 2 YAML not found: {yaml_in}")

    out_dir = Path(output_dir) if output_dir is not None else (data_dir / REPLAY_DATASET_NAME)
    if not out_dir.is_absolute():
        out_dir = (base_dir / out_dir).resolve()

    if clean and out_dir.exists():
        shutil.rmtree(out_dir)

    images_dir = out_dir / "train" / "images"
    labels_dir = out_dir / "train" / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with yaml_in.open("r", encoding="utf-8") as f:
        t2_config = yaml.safe_load(f)

    t2_base = Path(t2_config["path"])
    if not t2_base.is_absolute():
        t2_base = (base_dir / t2_base).resolve()
    t2_base = ensure_path_within_root(t2_base, root_guard)

    t2_train_img = ensure_path_within_root(t2_base / t2_config["train"], root_guard)
    t2_train_lbl = t2_train_img.parent / "labels"
    t2_val_img = t2_base / t2_config["val"]
    val_stems = {p.stem for p in t2_val_img.glob("*.*")} if t2_val_img.exists() else set()

    merged_labels: dict[str, set[str]] = {}

    print("Copying T2 data...")
    if t2_train_img.exists():
        for img_file in tqdm(sorted(t2_train_img.glob("*.*"))):
            if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            safe_link_or_copy(img_file, images_dir / img_file.name, allowed_root=root_guard)
            lbl_file = t2_train_lbl / f"{img_file.stem}.txt"
            if lbl_file.exists():
                merged_labels.setdefault(lbl_file.name, set()).update(_read_label_lines(lbl_file))

    print("Loading Exemplars from Memory...")
    if exemplars is None:
        if faiss_manager is None:
            from src.utils.faiss_manager import FaissManager

            faiss_manager = FaissManager()
        exemplars = faiss_manager.get_all_exemplars()

    seen_exemplars: set[Path] = set()

    print("Adding Exemplars...")
    for ex in tqdm(exemplars):
        raw_path = Path(ex["path"])
        img_path = raw_path if raw_path.is_absolute() else (base_dir / raw_path)
        img_path = ensure_path_within_root(img_path, root_guard)

        if img_path in seen_exemplars:
            continue
        if img_path.stem in val_stems:
            raise ValueError(
                f"Data leakage detected: exemplar {img_path.name} is present in validation split."
            )
        seen_exemplars.add(img_path)

        if not img_path.exists():
            continue

        dst_img = images_dir / img_path.name
        if not dst_img.exists():
            safe_link_or_copy(img_path, dst_img, allowed_root=root_guard)

        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        if lbl_path.exists():
            merged_labels.setdefault(lbl_path.name, set()).update(_read_label_lines(lbl_path))

    # Write merged, deduplicated, deterministically sorted label files
    for lbl_name, lines in sorted(merged_labels.items()):
        (labels_dir / lbl_name).write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")

    new_yaml = out_dir.parent / f"{out_dir.name}.yaml"
    try:
        rel_base = out_dir.parent.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        rel_base = out_dir.parent.resolve().as_posix()

    try:
        val_rel = os.path.relpath(t2_val_img.resolve(), out_dir.parent.resolve()).replace("\\", "/")
    except ValueError:
        val_rel = t2_val_img.resolve().as_posix()

    data_config = {
        "path": rel_base,
        "train": f"{out_dir.name}/train/images",
        "val": val_rel,
        "nc": int(t2_config.get("nc", len(t2_config["names"]))),
        "names": t2_config["names"],
    }

    with new_yaml.open("w", encoding="utf-8") as f:
        yaml.dump(data_config, f, sort_keys=False)

    print(f"Replay dataset created at {out_dir}")
    return str(new_yaml)


if __name__ == "__main__":
    create_replay_dataset()
