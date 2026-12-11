#!/usr/bin/env python3
"""Resize train/validation images to 160x128 grayscale; preserve normalized YOLO labels."""
from pathlib import Path
import argparse
import shutil
import sys

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def process_split(source_images: Path, source_labels: Path, dest_images: Path, dest_labels: Path):
    if not source_images.is_dir() or not source_labels.is_dir():
        raise FileNotFoundError(f"Expected both source directories:\n  {source_images}\n  {source_labels}")
    images = sorted(p for p in source_images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise ValueError(f"No images found in {source_images}")
    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in images:
        label = source_labels / f"{src.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"Missing label for {src}: {label}")
        image = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {src}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (160, 128), interpolation=cv2.INTER_AREA)
        dest_image = dest_images / f"{src.stem}.png"
        if not cv2.imwrite(str(dest_image), resized):
            raise RuntimeError(f"Could not write image: {dest_image}")
        # Coordinates are normalized to image width/height; resizing to a new W/H
        # leaves normalized YOLO cx, cy, width, height values unchanged.
        shutil.copy2(label, dest_labels / f"{src.stem}.txt")
        n += 1
    return n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "dataset" / "corridor_people")
    parser.add_argument("--overwrite", action="store_true", help="Replace generated processed directory")
    args = parser.parse_args()

    augmented = args.root / "augmented"
    raw = args.root / "raw"
    processed = args.root / "processed"
    if processed.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {processed}. Use --overwrite to rebuild it.")
        shutil.rmtree(processed)

    train_n = process_split(
        augmented / "images" / "train", augmented / "labels" / "train",
        processed / "images" / "train", processed / "labels" / "train",
    )
    val_n = process_split(
        raw / "images" / "val", raw / "labels" / "val",
        processed / "images" / "val", processed / "labels" / "val",
    )
    print("Preprocessing complete.")
    print(f"Train images (originals + augmentation): {train_n}")
    print(f"Validation images (original only): {val_n}")
    print("Every processed image: 160x128, one-channel grayscale PNG")
    print(f"Processed dataset: {processed}")
    print("Label boxes remain normalized YOLO format; empty label files are valid negatives.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
