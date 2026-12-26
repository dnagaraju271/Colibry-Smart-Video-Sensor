#!/usr/bin/env python3
"""Verify processed data paths, image shape, image/label pairing and box labels."""
from pathlib import Path
import argparse
import sys
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "dataset" / "corridor_people")
    args = parser.parse_args()
    base = args.root / "processed"
    total = 0
    for split in ("train", "val"):
        images_dir = base / "images" / split
        labels_dir = base / "labels" / split
        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise FileNotFoundError(f"Missing processed directories for {split}: {images_dir}, {labels_dir}")
        images = sorted(images_dir.glob("*.png"))
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels_dir.glob("*.txt")}
        if image_stems != label_stems:
            raise ValueError(f"{split}: image/label mismatch; missing labels={sorted(image_stems-label_stems)[:5]}, orphan labels={sorted(label_stems-image_stems)[:5]}")
        negatives = 0
        boxes = 0
        for image in images:
            arr = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
            if arr is None or arr.shape != (128, 160):
                raise ValueError(f"Bad image shape for {image}: {None if arr is None else arr.shape}; expected (128, 160) grayscale")
            label_path = labels_dir / f"{image.stem}.txt"
            lines = [line.strip() for line in label_path.read_text().splitlines() if line.strip()]
            if not lines:
                negatives += 1
            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"Invalid YOLO label in {label_path}: {line}")
                cls = int(parts[0])
                vals = list(map(float, parts[1:]))
                if cls != 0 or any(v < 0 or v > 1 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                    raise ValueError(f"Invalid normalized person box in {label_path}: {line}")
                boxes += 1
        total += len(images)
        print(f"{split}: {len(images)} images | {boxes} person boxes | {negatives} no-person images | verified 160x128 grayscale")
    print(f"All checks passed. Total processed images: {total}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
