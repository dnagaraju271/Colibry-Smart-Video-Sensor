from pathlib import Path
from collections import Counter
import csv
import math

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_1000/processed"
OUTPUT = ROOT / "runs/dataset_analysis/train_diverse_160_manifest_v2.csv"

SAMPLE_SIZE = 160
SEED = 43

POSITION_NAMES = [
    "top_left", "top_center", "top_right",
    "middle_left", "middle_center", "middle_right",
    "bottom_left", "bottom_center", "bottom_right",
]


def position_name(cx, cy):
    col = min(int(cx * 3), 2)
    row = min(int(cy * 3), 2)
    return POSITION_NAMES[row * 3 + col]


def read_boxes(path):
    boxes = []
    content = path.read_text().strip()

    if content:
        for line in content.splitlines():
            cls, cx, cy, w, h = map(float, line.split())
            if cls != 0:
                raise ValueError(f"Unexpected class in {path}")
            boxes.append((cx, cy, w, h))

    return boxes


def proportional_quotas(counts, total):
    population = sum(counts.values())
    exact = {key: total * value / population for key, value in counts.items()}
    quotas = {key: math.floor(value) for key, value in exact.items()}

    remaining = total - sum(quotas.values())
    order = sorted(
        counts,
        key=lambda key: exact[key] - quotas[key],
        reverse=True,
    )

    for key in order[:remaining]:
        quotas[key] += 1

    return quotas


def choose_diverse(candidates, quota, rng):
    if quota > len(candidates):
        raise ValueError("Requested more images than this group contains.")

    features = {}
    population = Counter()

    for row in candidates:
        # Positions and sizes include individual people, not just
        # the median person in a multi-person scene.
        current = {
            f"brightness_{row['brightness_bin']}",
            f"contrast_{row['contrast_bin']}",
        }
        current.update(f"position_{v}" for v in row["positions"])
        current.update(f"size_{v}" for v in row["box_sizes"])

        features[row["image_id"]] = current
        population.update(current)

    remaining = list(candidates)
    rng.shuffle(remaining)

    selected = []
    covered = Counter()

    while len(selected) < quota:
        best_index = None
        best_score = -1.0

        for i, row in enumerate(remaining):
            current = features[row["image_id"]]
            # Prioritize rare, not-yet-covered conditions.
            components = [
                1.0 / (
                    math.sqrt(max(population[f], 1))
                    * (1 + covered[f])
                )
                for f in current
            ]
            score = sum(components) / max(len(components), 1)
            score += float(rng.random()) * 1e-9

            if score > best_score:
                best_score = score
                best_index = i

        row = remaining.pop(best_index)
        selected.append(row)
        covered.update(features[row["image_id"]])

    return selected


def main():
    image_dir = DATASET / "images/train"
    label_dir = DATASET / "labels/train"

    images = {p.stem: p for p in image_dir.glob("*.png")}
    labels = {p.stem: p for p in label_dir.glob("*.txt")}

    if set(images) != set(labels):
        raise RuntimeError("Image/label filename mismatch.")

    rows = []
    all_areas = []

    for image_id in sorted(images):
        with Image.open(images[image_id]) as im:
            pixels = np.asarray(im.convert("L"), dtype=np.float32)

        if pixels.shape != (128, 160):
            raise ValueError(f"Unexpected image dimensions: {image_id}")

        boxes = read_boxes(labels[image_id])
        count = len(boxes)

        if count == 0:
            group = "empty"
        elif count == 1:
            group = "one_person"
        else:
            group = "multiple_people"

        areas = [w * h for _, _, w, h in boxes]
        all_areas.extend(areas)

        rows.append({
            "image_id": image_id,
            "image_path": str(images[image_id].relative_to(ROOT)),
            "label_path": str(labels[image_id].relative_to(ROOT)),
            "person_count": count,
            "count_group": group,
            "boxes": boxes,
            "areas": areas,
            "brightness": float(pixels.mean() / 255.0),
            "contrast": float(pixels.std() / 255.0),
        })

    if len(rows) < SAMPLE_SIZE:
        raise RuntimeError("Not enough training images.")

    area_bounds = np.quantile(all_areas, [1 / 3, 2 / 3])
    brightness_bounds = np.quantile(
        [r["brightness"] for r in rows], [0.25, 0.5, 0.75]
    )
    contrast_bounds = np.quantile(
        [r["contrast"] for r in rows], [0.25, 0.5, 0.75]
    )

    for row in rows:
        row["brightness_bin"] = int(
            np.digitize(row["brightness"], brightness_bounds)
        )
        row["contrast_bin"] = int(
            np.digitize(row["contrast"], contrast_bounds)
        )

        sizes = []
        positions = []

        for area, (cx, cy, _, _) in zip(row["areas"], row["boxes"]):
            if area <= area_bounds[0]:
                sizes.append("small")
            elif area <= area_bounds[1]:
                sizes.append("medium")
            else:
                sizes.append("large")

            positions.append(position_name(cx, cy))

        row["box_sizes"] = sizes
        row["positions"] = positions

        if row["areas"]:
            median_area = float(np.median(row["areas"]))
            row["median_box_area"] = median_area
            if median_area <= area_bounds[0]:
                row["median_size_group"] = "small"
            elif median_area <= area_bounds[1]:
                row["median_size_group"] = "medium"
            else:
                row["median_size_group"] = "large"
        else:
            row["median_box_area"] = 0.0
            row["median_size_group"] = "no_person"

    source_counts = Counter(r["count_group"] for r in rows)
    quotas = proportional_quotas(source_counts, SAMPLE_SIZE)

    rng = np.random.default_rng(SEED)
    selected = []

    for group in ["empty", "one_person", "multiple_people"]:
        candidates = [r for r in rows if r["count_group"] == group]
        chosen = choose_diverse(candidates, quotas[group], rng)
        selected.extend(chosen)

    # Sort for easy reproducibility and inspection.
    selected.sort(key=lambda r: r["image_id"])

    ids = [r["image_id"] for r in selected]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate image IDs detected.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "image_id", "image_path", "label_path",
        "person_count", "count_group", "median_box_area",
        "median_size_group", "box_sizes", "positions",
        "brightness", "brightness_bin", "contrast", "contrast_bin",
    ]

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in selected:
            record = {key: row[key] for key in fields}
            record["box_sizes"] = ";".join(row["box_sizes"])
            record["positions"] = ";".join(row["positions"])
            writer.writerow(record)

    print("\n=== BALANCED DIVERSE SAMPLE V2 ===")
    print("Source images:", len(rows))
    print("Selected images:", len(selected))
    print("Unique IDs:", len(set(ids)))
    print("Duplicate IDs:", len(ids) - len(set(ids)))
    print("Image copies created: 0")
    print("Manifest:", OUTPUT)

    print("\nCount-group proportions: source -> sample")
    sample_counts = Counter(r["count_group"] for r in selected)
    for group in ["empty", "one_person", "multiple_people"]:
        print(
            f"{group}: {source_counts[group]}/{len(rows)} -> "
            f"{sample_counts[group]}/{len(selected)}"
        )

    person_sizes = Counter(
        size for row in selected for size in row["box_sizes"]
    )
    person_positions = Counter(
        pos for row in selected for pos in row["positions"]
    )

    print("\nIndividual person sizes:", dict(person_sizes))
    print("Individual person positions:", dict(person_positions))
    print(
        "Brightness bins:",
        dict(Counter(r["brightness_bin"] for r in selected)),
    )
    print(
        "Contrast bins:",
        dict(Counter(r["contrast_bin"] for r in selected)),
    )


if __name__ == "__main__":
    main()
