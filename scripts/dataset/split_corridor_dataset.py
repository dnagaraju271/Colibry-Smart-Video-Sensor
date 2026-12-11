#!/usr/bin/env python3
"""Split labeled corridor images by source image into train/validation sets."""
from pathlib import Path
import argparse
import random
import shutil
import sys

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CATEGORIES = ("one_person", "multiple_people", "no_people_hardnegatives")


def validate_label_file(path: Path) -> None:
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_no}: expected YOLO 'class x_center y_center width height'")
        try:
            cls = int(parts[0])
            vals = [float(x) for x in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: label values must be numeric") from exc
        if cls != 0:
            raise ValueError(f"{path}:{line_no}: this dataset expects person class ID 0, got {cls}")
        cx, cy, w, h = vals
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path}:{line_no}: box values must be normalized to [0,1] and width/height > 0")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "dataset" / "corridor_people")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace generated raw split directory")
    args = parser.parse_args()

    if not 0.05 <= args.val_fraction <= 0.5:
        parser.error("--val-fraction must be between 0.05 and 0.5")
    original = args.root / "original"
    raw = args.root / "raw"
    if not original.is_dir():
        raise FileNotFoundError(f"Original dataset directory not found: {original}")
    if raw.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {raw}. Use --overwrite to rebuild it.")
        shutil.rmtree(raw)

    rng = random.Random(args.seed)
    all_count = 0
    summary = {}
    for category in CATEGORIES:
        img_dir = original / category / "images"
        label_dir = original / category / "labels"
        if not img_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(
                f"Missing category folders for {category}. Expected:\n  {img_dir}\n  {label_dir}"
            )
        images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if len(images) < 2:
            raise ValueError(f"Need at least 2 images in {img_dir} so both train and validation can contain this category; found {len(images)}")
        records = []
        for image in images:
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"Missing label file for {image}: expected {label}. For a negative image, create an empty .txt file.")
            validate_label_file(label)
            if category == "no_people_hardnegatives" and label.read_text().strip():
                raise ValueError(f"Negative image must have an empty label file: {label}")
            if category == "one_person" and len([x for x in label.read_text().splitlines() if x.strip()]) != 1:
                raise ValueError(f"one_person label must contain exactly one person box: {label}")
            if category == "multiple_people" and len([x for x in label.read_text().splitlines() if x.strip()]) < 2:
                raise ValueError(f"multiple_people label must contain at least two person boxes: {label}")
            records.append((image, label))

        rng.shuffle(records)
        n_val = max(1, round(len(records) * args.val_fraction))
        n_val = min(n_val, len(records) - 1)
        val_records = records[:n_val]
        train_records = records[n_val:]
        for split, split_records in (("train", train_records), ("val", val_records)):
            out_images = raw / "images" / split
            out_labels = raw / "labels" / split
            out_images.mkdir(parents=True, exist_ok=True)
            out_labels.mkdir(parents=True, exist_ok=True)
            for image, label in split_records:
                # Prefix the category to prevent duplicate filenames across folders.
                new_stem = f"{category}__{image.stem}"
                shutil.copy2(image, out_images / f"{new_stem}{image.suffix.lower()}")
                shutil.copy2(label, out_labels / f"{new_stem}.txt")
        summary[category] = {"total": len(records), "train": len(train_records), "val": len(val_records)}
        all_count += len(records)

    print(f"Split {all_count} original images into: {raw}")
    for category, values in summary.items():
        print(f"{category}: {values['total']} total | {values['train']} train | {values['val']} validation")
    print("Important: augment only the training split; validation remains original and unaugmented.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
