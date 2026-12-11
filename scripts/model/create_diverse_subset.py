from pathlib import Path
from collections import Counter, defaultdict
import csv

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_1000/processed"
OUTPUT = ROOT / "runs/dataset_analysis/train_diverse_160_manifest.csv"

SAMPLE_SIZE = 160
SEED = 42


def read_boxes(label_path):
    boxes = []
    content = label_path.read_text().strip()

    if content:
        for line in content.splitlines():
            cls, cx, cy, w, h = map(float, line.split())
            if cls != 0:
                raise ValueError(
                    f"Unexpected class in {label_path}: {cls}"
                )
            boxes.append((cx, cy, w, h))

    return boxes


def quantile_bins(values):
    thresholds = np.quantile(values, [0.25, 0.50, 0.75])
    return np.digitize(values, thresholds).astype(int), thresholds


def main():
    image_dir = DATASET / "images/train"
    label_dir = DATASET / "labels/train"

    images = {p.stem: p for p in image_dir.glob("*.png")}
    labels = {p.stem: p for p in label_dir.glob("*.txt")}

    if set(images) != set(labels):
        raise RuntimeError(
            "Image/label filenames do not match. "
            "Fix the mismatch before sampling."
        )

    if len(images) < SAMPLE_SIZE:
        raise RuntimeError(
            f"Need {SAMPLE_SIZE} images but found {len(images)}."
        )

    rows = []

    for image_id in sorted(images):
        image_path = images[image_id]
        label_path = labels[image_id]

        with Image.open(image_path) as im:
            pixels = np.asarray(im.convert("L"), dtype=np.float32)

        if pixels.shape != (128, 160):
            raise ValueError(
                f"Unexpected image shape: {image_path} {pixels.shape}"
            )

        boxes = read_boxes(label_path)
        count = len(boxes)

        brightness = float(pixels.mean() / 255.0)
        contrast = float(pixels.std() / 255.0)

        if count == 0:
            median_area = 0.0
            center_x = -1.0
            center_y = -1.0
            count_group = "empty"
            position = "no_person"
        else:
            areas = [w * h for _, _, w, h in boxes]
            median_area = float(np.median(areas))
            center_x = float(np.median([cx for cx, _, _, _ in boxes]))
            center_y = float(np.median([cy for _, cy, _, _ in boxes]))
            count_group = "one_person" if count == 1 else "multiple_people"

            if center_x < 1 / 3:
                horizontal = "left"
            elif center_x < 2 / 3:
                horizontal = "center"
            else:
                horizontal = "right"

            if center_y < 1 / 3:
                vertical = "top"
            elif center_y < 2 / 3:
                vertical = "middle"
            else:
                vertical = "bottom"

            position = f"{vertical}_{horizontal}"

        rows.append({
            "image_id": image_id,
            "image_path": str(image_path.relative_to(ROOT)),
            "label_path": str(label_path.relative_to(ROOT)),
            "person_count": count,
            "count_group": count_group,
            "median_box_area": median_area,
            "center_x": center_x,
            "center_y": center_y,
            "position": position,
            "brightness": brightness,
            "contrast": contrast,
        })

    # Define size groups using the distribution in this dataset.
    nonempty = [r["median_box_area"] for r in rows if r["person_count"] > 0]
    area_q1, area_q2 = np.quantile(nonempty, [1/3, 2/3])

    brightness_bins, brightness_thresholds = quantile_bins(
        [r["brightness"] for r in rows]
    )
    contrast_bins, contrast_thresholds = quantile_bins(
        [r["contrast"] for r in rows]
    )

    for i, row in enumerate(rows):
        if row["person_count"] == 0:
            row["size_group"] = "no_person"
        elif row["median_box_area"] <= area_q1:
            row["size_group"] = "small"
        elif row["median_box_area"] <= area_q2:
            row["size_group"] = "medium"
        else:
            row["size_group"] = "large"

        row["brightness_bin"] = int(brightness_bins[i])
        row["contrast_bin"] = int(contrast_bins[i])

        # Each image belongs to one reproducible diversity group.
        row["stratum"] = (
            row["count_group"],
            row["size_group"],
            row["position"],
            row["brightness_bin"],
            row["contrast_bin"],
        )

    # Round-robin over strata: choose from many different groups before
    # taking a second image from any group. No image ID is selected twice.
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)

    for row in rows:
        groups[row["stratum"]].append(row)

    keys = list(groups)
    rng.shuffle(keys)

    for key in keys:
        rng.shuffle(groups[key])

    selected = []
    while len(selected) < SAMPLE_SIZE:
        added_this_round = 0

        for key in keys:
            if groups[key]:
                selected.append(groups[key].pop())
                added_this_round += 1

                if len(selected) == SAMPLE_SIZE:
                    break

        if added_this_round == 0:
            raise RuntimeError("Not enough distinct candidates.")

    selected_ids = [r["image_id"] for r in selected]
    if len(set(selected_ids)) != SAMPLE_SIZE:
        raise RuntimeError("Duplicate images found in sample.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_id", "image_path", "label_path",
        "person_count", "count_group", "median_box_area",
        "size_group", "center_x", "center_y", "position",
        "brightness", "brightness_bin", "contrast", "contrast_bin",
    ]

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in selected:
            writer.writerow({k: row[k] for k in fieldnames})

    print("\n=== DIVERSE TRAINING SAMPLE ===")
    print("Original training images:", len(rows))
    print("Selected images:", len(selected))
    print("Unique image IDs:", len(set(selected_ids)))
    print("Duplicate IDs:", len(selected_ids) - len(set(selected_ids)))
    print("Selection seed:", SEED)
    print("Images copied:", 0)
    print("Output manifest:", OUTPUT)

    print("\nPerson-count distribution:")
    print(dict(Counter(r["count_group"] for r in selected)))

    print("\nPerson-size distribution:")
    print(dict(Counter(r["size_group"] for r in selected)))

    print("\nPosition distribution:")
    print(dict(Counter(r["position"] for r in selected)))

    print("\nBrightness-bin distribution:")
    print(dict(Counter(r["brightness_bin"] for r in selected)))

    print("\nContrast-bin distribution:")
    print(dict(Counter(r["contrast_bin"] for r in selected)))

    print("\nDataset-derived size thresholds:")
    print("Small/medium boundary:", float(area_q1))
    print("Medium/large boundary:", float(area_q2))

    print("\nBrightness quartile thresholds:",
          brightness_thresholds.tolist())
    print("Contrast quartile thresholds:",
          contrast_thresholds.tolist())


if __name__ == "__main__":
    main()
