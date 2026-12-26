from pathlib import Path
from collections import Counter
import csv
import math

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_1000/processed"
OUTPUT = ROOT / "runs/dataset_analysis/train_visible_24px_manifest.csv"

SAMPLE_SIZE = 160
SEED = 48
IMAGE_HEIGHT = 128
MIN_PERSON_HEIGHT_PX = 24

POSITIONS = [
    "top_left", "top_center", "top_right",
    "middle_left", "middle_center", "middle_right",
    "bottom_left", "bottom_center", "bottom_right",
]


def position_name(cx, cy):
    col = min(int(cx * 3), 2)
    row = min(int(cy * 3), 2)
    return POSITIONS[row * 3 + col]


def person_size(height_px):
    if height_px < 32:
        return "small_visible"
    if height_px < 48:
        return "medium_visible"
    return "large_visible"


def read_boxes(path):
    boxes = []
    content = path.read_text().strip()

    if not content:
        return boxes

    for line_number, line in enumerate(content.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"{path}:{line_number}: expected 5 label values"
            )

        cls, cx, cy, width, height = map(float, parts)
        if cls != 0:
            raise ValueError(
                f"{path}:{line_number}: unexpected class {cls}"
            )

        if not (
            np.isfinite([cx, cy, width, height]).all()
            and 0 <= cx <= 1
            and 0 <= cy <= 1
            and 0 < width <= 1
            and 0 < height <= 1
        ):
            raise ValueError(
                f"{path}:{line_number}: invalid bounding box"
            )

        boxes.append({
            "cx": cx,
            "cy": cy,
            "width": width,
            "height_px": height * IMAGE_HEIGHT,
        })

    return boxes


def proportional_quotas(counts, total):
    population = sum(counts.values())
    exact = {
        key: total * count / population
        for key, count in counts.items()
    }
    quotas = {
        key: math.floor(value)
        for key, value in exact.items()
    }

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
        raise ValueError("Sample quota exceeds available images.")

    if quota == 0:
        return []

    features_by_id = {}
    frequency = Counter()

    for row in candidates:
        features = {
            f"brightness_{row['brightness_bin']}",
            f"contrast_{row['contrast_bin']}",
            f"ignored_count_{row['ignored_count_group']}",
        }

        features.update(
            f"position_{value}" for value in row["visible_positions"]
        )
        features.update(
            f"size_{value}" for value in row["visible_sizes"]
        )

        features_by_id[row["image_id"]] = features
        frequency.update(features)

    remaining = list(candidates)
    rng.shuffle(remaining)

    selected = []
    covered = Counter()

    while len(selected) < quota:
        best_index = None
        best_score = -1.0

        for index, row in enumerate(remaining):
            features = features_by_id[row["image_id"]]

            # Prefer images covering underrepresented conditions.
            score = sum(
                1.0 / (
                    math.sqrt(max(frequency[feature], 1))
                    * (1 + covered[feature])
                )
                for feature in features
            ) / max(len(features), 1)

            if score > best_score:
                best_score = score
                best_index = index

        chosen = remaining.pop(best_index)
        selected.append(chosen)
        covered.update(features_by_id[chosen["image_id"]])

    return selected


def main():
    image_dir = DATASET / "images/train"
    label_dir = DATASET / "labels/train"

    images = {p.stem: p for p in image_dir.glob("*.png")}
    labels = {p.stem: p for p in label_dir.glob("*.txt")}

    if set(images) != set(labels):
        raise RuntimeError("Training image/label IDs do not match.")
    if len(images) < SAMPLE_SIZE:
        raise RuntimeError("Not enough source images for the sample.")

    rows = []

    for image_id in sorted(images):
        with Image.open(images[image_id]) as im:
            pixels = np.asarray(im.convert("L"), dtype=np.float32)

        if pixels.shape != (128, 160):
            raise ValueError(
                f"Unexpected dimensions for {image_id}: {pixels.shape}"
            )

        boxes = read_boxes(labels[image_id])
        visible = [
            box for box in boxes
            if box["height_px"] >= MIN_PERSON_HEIGHT_PX
        ]
        ignored = [
            box for box in boxes
            if box["height_px"] < MIN_PERSON_HEIGHT_PX
        ]

        visible_heights = [box["height_px"] for box in visible]

        if len(visible) == 0:
            group = "no_visible_person"
        elif len(visible) == 1:
            group = "one_visible_person"
        else:
            group = "multiple_visible_people"

        if ignored == []:
            ignored_group = "none"
        elif len(ignored) == 1:
            ignored_group = "one"
        else:
            ignored_group = "multiple"

        rows.append({
            "image_id": image_id,
            "image_path": str(images[image_id].relative_to(ROOT)),
            "label_path": str(labels[image_id].relative_to(ROOT)),
            "original_box_count": len(boxes),
            "visible_box_count": len(visible),
            "ignored_small_box_count": len(ignored),
            "count_group": group,
            "ignored_count_group": ignored_group,
            "visible_heights_px": visible_heights,
            "visible_sizes": [
                person_size(height) for height in visible_heights
            ],
            "visible_positions": [
                position_name(box["cx"], box["cy"]) for box in visible
            ],
            "brightness": float(pixels.mean() / 255.0),
            "contrast": float(pixels.std() / 255.0),
        })

    brightness_limits = np.quantile(
        [row["brightness"] for row in rows], [0.25, 0.5, 0.75]
    )
    contrast_limits = np.quantile(
        [row["contrast"] for row in rows], [0.25, 0.5, 0.75]
    )

    for row in rows:
        row["brightness_bin"] = int(
            np.digitize(row["brightness"], brightness_limits)
        )
        row["contrast_bin"] = int(
            np.digitize(row["contrast"], contrast_limits)
        )

    source_counts = Counter(row["count_group"] for row in rows)
    quotas = proportional_quotas(source_counts, SAMPLE_SIZE)

    rng = np.random.default_rng(SEED)
    selected = []

    for group in [
        "no_visible_person",
        "one_visible_person",
        "multiple_visible_people",
    ]:
        candidates = [
            row for row in rows if row["count_group"] == group
        ]
        selected.extend(
            choose_diverse(candidates, quotas[group], rng)
        )

    selected.sort(key=lambda row: row["image_id"])
    selected_ids = [row["image_id"] for row in selected]

    if len(selected) != SAMPLE_SIZE or len(set(selected_ids)) != SAMPLE_SIZE:
        raise RuntimeError("Sample size or unique-ID check failed.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "image_id",
        "image_path",
        "label_path",
        "min_person_height_px",
        "original_box_count",
        "visible_box_count",
        "ignored_small_box_count",
        "count_group",
        "brightness",
        "brightness_bin",
        "contrast",
        "contrast_bin",
        "visible_heights_px",
        "visible_sizes",
        "visible_positions",
    ]

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in selected:
            record = {field: row[field] for field in fields if field in row}
            record["min_person_height_px"] = MIN_PERSON_HEIGHT_PX
            record["visible_heights_px"] = ";".join(
                f"{height:.2f}" for height in row["visible_heights_px"]
            )
            record["visible_sizes"] = ";".join(row["visible_sizes"])
            record["visible_positions"] = ";".join(
                row["visible_positions"]
            )
            writer.writerow(record)

    selected_groups = Counter(row["count_group"] for row in selected)
    selected_visible_boxes = sum(
        row["visible_box_count"] for row in selected
    )
    selected_ignored_boxes = sum(
        row["ignored_small_box_count"] for row in selected
    )

    print("\n=== VISIBILITY-AWARE 160-IMAGE SAMPLE ===")
    print("Source images:", len(rows))
    print("Selected images:", len(selected))
    print("Unique image IDs:", len(set(selected_ids)))
    print("Duplicate IDs:", len(selected_ids) - len(set(selected_ids)))
    print("Image copies created: 0")
    print("Minimum person height:", MIN_PERSON_HEIGHT_PX, "pixels")
    print("Eligible boxes in selected sample:", selected_visible_boxes)
    print("Small boxes to ignore in selected sample:", selected_ignored_boxes)

    print("\nSource group counts:")
    print(dict(source_counts))
    print("Sample group counts:")
    print(dict(selected_groups))

    print("\nVisible person size distribution:")
    print(dict(Counter(
        size for row in selected for size in row["visible_sizes"]
    )))

    print("\nVisible person position distribution:")
    print(dict(Counter(
        position
        for row in selected for position in row["visible_positions"]
    )))

    print("\nBrightness bins:")
    print(dict(Counter(row["brightness_bin"] for row in selected)))

    print("Contrast bins:")
    print(dict(Counter(row["contrast_bin"] for row in selected)))

    print("\nManifest:", OUTPUT)


if __name__ == "__main__":
    main()
