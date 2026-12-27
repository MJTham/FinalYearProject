"""
PSEUDOCODE / STEPS:
1. Define Configuration Constants (Repo-relative paths, Classes, Class Names via src.config).
2. Define the 'process_dataset' function that splits data into Task 1 and Task 2:
    2.1. Define source and destination directories for images and labels.
    2.2. Create destination directories if they don't exist (clean rebuild optional).
    2.3. Check if the source label directory exists; skip if missing.
    2.4. Loop deterministically (sorted) through every label file in the source directory:
         2.4.1. Read all lines (objects) from the label file.
         2.4.2. Filter lines: Check if class ID belongs to Task 1 or Task 2.
         2.4.3. Find the corresponding image file (checking multiple extensions).
         2.4.4. Save the filtered label file to the respective Task folder.
         2.4.5. Safely link (or copy) the image within the allowed data root.
3. Define the 'create_yaml' function to generate portable YOLO dataset configuration files.
4. Main Execution Block:
    4.1. Process both 'train' and 'valid' splits and verify zero train/val stem leakage.
    4.2. Generate repo-relative YAML files for Task 1 and Task 2.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

# Allow running directly as `python src/01_prepare_data.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_CONFIG,
    TASK1_CLASSES,
    TASK2_CLASSES,
    VOC_CLASSES,
    safe_link_or_copy,
)

T1_CLASSES = set(TASK1_CLASSES)
T2_CLASSES = set(TASK2_CLASSES)
NAMES = list(VOC_CLASSES)


def process_dataset(
    split: str,
    source_dir: Path | None = None,
    t1_dir: Path | None = None,
    t2_dir: Path | None = None,
    allowed_root: Path | None = None,
    clean: bool = False,
) -> set[str]:
    """Filter VOC labels for a split into Task 1 (0-9) and Task 2 (10-19)."""
    data_dir = DEFAULT_CONFIG.data_dir
    src_root = Path(source_dir) if source_dir is not None else (data_dir / "VOC")
    dst_t1 = Path(t1_dir) if t1_dir is not None else (data_dir / "VOC_T1")
    dst_t2 = Path(t2_dir) if t2_dir is not None else (data_dir / "VOC_T2")
    root_guard = Path(allowed_root) if allowed_root is not None else src_root

    src_images = src_root / split / "images"
    src_labels = src_root / split / "labels"

    t1_images = dst_t1 / split / "images"
    t1_labels = dst_t1 / split / "labels"
    t2_images = dst_t2 / split / "images"
    t2_labels = dst_t2 / split / "labels"

    for p in (t1_images, t1_labels, t2_images, t2_labels):
        if clean and p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    if not src_labels.exists():
        print(f"Warning: {src_labels} does not exist. Skipping {split}.")
        return set()

    processed_stems: set[str] = set()
    for label_file in tqdm(sorted(src_labels.glob("*.txt")), desc=f"Processing {split}"):
        with label_file.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        t1_lines: list[str] = []
        t2_lines: list[str] = []

        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            try:
                cls_id = int(parts[0])
            except ValueError:
                continue

            if cls_id in T1_CLASSES:
                t1_lines.append(line)
            elif cls_id in T2_CLASSES:
                t2_lines.append(line)

        image_file = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            temp = src_images / (label_file.stem + ext)
            if temp.exists():
                image_file = temp
                break

        if image_file is None:
            continue

        if t1_lines:
            with (t1_labels / label_file.name).open("w", encoding="utf-8") as f:
                f.writelines(t1_lines)
            safe_link_or_copy(image_file, t1_images / image_file.name, allowed_root=root_guard)
            processed_stems.add(label_file.stem)

        if t2_lines:
            with (t2_labels / label_file.name).open("w", encoding="utf-8") as f:
                f.writelines(t2_lines)
            safe_link_or_copy(image_file, t2_images / image_file.name, allowed_root=root_guard)
            processed_stems.add(label_file.stem)

    return processed_stems


def create_yaml(name: str, path_dir: Path | str, base_dir: Path | None = None) -> Path:
    """Write a portable YOLO dataset YAML file."""
    target_base = Path(base_dir) if base_dir is not None else DEFAULT_CONFIG.data_dir
    target_base.mkdir(parents=True, exist_ok=True)

    path_obj = Path(path_dir)
    try:
        yaml_path_str = path_obj.resolve().relative_to(DEFAULT_CONFIG.base_dir.resolve()).as_posix()
    except ValueError:
        yaml_path_str = path_obj.as_posix()

    data = {
        "path": yaml_path_str,
        "train": "train/images",
        "val": "valid/images",
        "nc": len(NAMES),
        "names": NAMES,
    }
    out_file = target_base / f"{name}.yaml"
    with out_file.open("w", encoding="utf-8") as f:
        yaml.dump(data, f, sort_keys=False)
    return out_file


def main(data_dir: Path | None = None, clean: bool = False) -> None:
    base_dir = Path(data_dir).resolve() if data_dir is not None else DEFAULT_CONFIG.data_dir
    source_dir = base_dir / "VOC"
    t1_dir = base_dir / "VOC_T1"
    t2_dir = base_dir / "VOC_T2"

    print("Preparing T1 and T2 datasets...")
    train_stems = process_dataset("train", source_dir, t1_dir, t2_dir, allowed_root=source_dir, clean=clean)
    val_stems = process_dataset("valid", source_dir, t1_dir, t2_dir, allowed_root=source_dir, clean=clean)

    overlap = train_stems & val_stems
    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} shared image stems between train and valid."
        )

    create_yaml("VOC_T1", t1_dir, base_dir=base_dir)
    create_yaml("VOC_T2", t2_dir, base_dir=base_dir)
    print("Data preparation complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split PASCAL VOC into Task 1 and Task 2 datasets.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data directory")
    parser.add_argument("--clean", action="store_true", help="Clean existing T1/T2 directories first")
    args = parser.parse_args()
    main(data_dir=args.data_dir, clean=args.clean)
