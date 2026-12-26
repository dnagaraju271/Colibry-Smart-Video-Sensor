#!/usr/bin/env python3
"""Copy training data plus five augmented variants; transform YOLO boxes for geometry changes."""
from pathlib import Path
import argparse
import shutil
import sys

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_yolo(path: Path):
    boxes = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_no}: expected 5 YOLO values")
        cls = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        boxes.append((cls, cx, cy, bw, bh))
    return boxes


def write_yolo(path: Path, boxes) -> None:
    lines = [f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cls, cx, cy, bw, bh in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def transform_boxes(boxes, matrix, width, height):
    result = []
    for cls, cx, cy, bw, bh in boxes:
        x1, y1 = (cx - bw / 2) * width, (cy - bh / 2) * height
        x2, y2 = (cx + bw / 2) * width, (cy + bh / 2) * height
        corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]], dtype=np.float32)
        tx = corners @ matrix.T
        nx1 = float(np.clip(tx[:, 0].min(), 0, width))
        ny1 = float(np.clip(tx[:, 1].min(), 0, height))
        nx2 = float(np.clip(tx[:, 0].max(), 0, width))
        ny2 = float(np.clip(tx[:, 1].max(), 0, height))
        if nx2 - nx1 < 2 or ny2 - ny1 < 2:
            continue
        ncx, ncy = (nx1 + nx2) / (2 * width), (ny1 + ny2) / (2 * height)
        nbw, nbh = (nx2 - nx1) / width, (ny2 - ny1) / height
        result.append((cls, float(np.clip(ncx, 0, 1)), float(np.clip(ncy, 0, 1)), float(np.clip(nbw, 1e-6, 1)), float(np.clip(nbh, 1e-6, 1))))
    return result


def affine_variant(image, boxes, angle=0.0, scale=1.0):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale).astype(np.float32)
    altered = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return altered, transform_boxes(boxes, matrix, w, h)


def save_variant(image, boxes, out_images: Path, out_labels: Path, stem: str, suffix: str):
    image_path = out_images / f"{stem}__{suffix}.png"
    label_path = out_labels / f"{stem}__{suffix}.txt"
    if not cv2.imwrite(str(image_path), image):
        raise RuntimeError(f"Could not write image: {image_path}")
    write_yolo(label_path, boxes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "dataset" / "corridor_people")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace generated augmented directory")
    args = parser.parse_args()

    raw = args.root / "raw"
    output = args.root / "augmented"
    in_images, in_labels = raw / "images" / "train", raw / "labels" / "train"
    if not in_images.is_dir() or not in_labels.is_dir():
        raise FileNotFoundError("Training split missing. Run split_corridor_dataset.py first.")
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {output}. Use --overwrite to rebuild it.")
        shutil.rmtree(output)

    out_images, out_labels = output / "images" / "train", output / "labels" / "train"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    images = sorted(p for p in in_images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise ValueError(f"No training images found in {in_images}")
    variants_written = 0

    for src in images:
        label_path = in_labels / f"{src.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label file: {label_path}")
        image = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {src}")
        boxes = read_yolo(label_path)
        h, w = image.shape[:2]

        # Keep each original in the training set.
        if not cv2.imwrite(str(out_images / f"{src.stem}.png"), image):
            raise RuntimeError(f"Could not write original image {src}")
        write_yolo(out_labels / f"{src.stem}.txt", boxes)

        # Variant 1: mild Gaussian blur.
        save_variant(cv2.GaussianBlur(image, (3, 3), 0.55), boxes, out_images, out_labels, src.stem, "blur")

        # Variant 2: dimmer lighting and variant 3: brighter lighting.
        dim = cv2.convertScaleAbs(image, alpha=0.82, beta=-5)
        bright = cv2.convertScaleAbs(image, alpha=1.12, beta=5)
        save_variant(dim, boxes, out_images, out_labels, src.stem, "dim")
        save_variant(bright, boxes, out_images, out_labels, src.stem, "bright")

        # Variant 4: small rotation. Transform bounding boxes with the exact affine matrix.
        angle = float(rng.uniform(-7.0, 7.0))
        rotated, rotated_boxes = affine_variant(image, boxes, angle=angle, scale=1.0)
        save_variant(rotated, rotated_boxes, out_images, out_labels, src.stem, "rotate")

        # Variant 5: small zoom in or out. Transform boxes as well.
        scale = float(rng.choice([0.92, 1.08]))
        scaled, scaled_boxes = affine_variant(image, boxes, angle=0.0, scale=scale)
        save_variant(scaled, scaled_boxes, out_images, out_labels, src.stem, "scale")
        variants_written += 5

    print(f"Original training images copied: {len(images)}")
    print(f"Augmented variants generated: {variants_written}")
    print(f"Total training images now: {len(images) + variants_written}")
    print(f"Output images: {out_images}")
    print(f"Output labels: {out_labels}")
    print("Validation data was not augmented.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
