from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_1000/processed"
MANIFEST = (
    ROOT / "runs/dataset_analysis"
    / "train_diverse_160_manifest_v2.csv"
)

IMAGE_HEIGHT = 128
THRESHOLDS = [16, 20, 24, 28, 32]


def read_person_heights(label_path):
    heights = []
    text = label_path.read_text().strip()

    if not text:
        return heights

    for line_num, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"{label_path}:{line_num}: expected 5 values"
            )

        cls, cx, cy, width, height = map(float, parts)

        if cls != 0:
            raise ValueError(
                f"{label_path}:{line_num}: unexpected class {cls}"
            )

        if not np.isfinite([cx, cy, width, height]).all():
            raise ValueError(f"Non-finite annotation: {label_path}")

        if not (0 <= cy <= 1 and 0 < height <= 1):
            raise ValueError(f"Invalid person box: {label_path}")

        heights.append(height * IMAGE_HEIGHT)

    return heights


def report(name, label_paths):
    all_heights = []
    per_image = []

    for label_path in label_paths:
        heights = read_person_heights(label_path)
        all_heights.extend(heights)
        per_image.append(heights)

    values = np.asarray(all_heights, dtype=float)

    print(f"\n=== {name} ===")
    print("Images:", len(per_image))
    print("Total person boxes:", len(values))

    if len(values):
        print(
            "Height percentiles [10, 25, 50, 75, 90]:",
            np.round(np.percentile(values, [10, 25, 50, 75, 90]), 2).tolist(),
        )
        print("Minimum / maximum height:", round(float(values.min()), 2),
              "/", round(float(values.max()), 2))

    print("\nMinimum height | Kept boxes | Retained | Images with eligible people")
    for threshold in THRESHOLDS:
        kept = sum(
            sum(height >= threshold for height in heights)
            for heights in per_image
        )
        active_images = sum(
            any(height >= threshold for height in heights)
            for heights in per_image
        )
        percentage = 100.0 * kept / max(len(values), 1)

        print(
            f"{threshold:15d} | {kept:10d} | "
            f"{percentage:7.2f}% | {active_images:5d}/{len(per_image)}"
        )


def main():
    for split in ("train", "val"):
        label_dir = DATASET / "labels" / split
        paths = sorted(label_dir.glob("*.txt"))

        if not paths:
            raise FileNotFoundError(f"No labels found in {label_dir}")

        report(f"FULL {split.upper()} DATASET", paths)

    if MANIFEST.exists():
        with MANIFEST.open(newline="") as f:
            rows = list(csv.DictReader(f))

        paths = [ROOT / row["label_path"] for row in rows]
        if not all(path.exists() for path in paths):
            raise FileNotFoundError("A label referenced by the sample is missing.")

        report("DIVERSE 160-IMAGE SAMPLE", paths)
    else:
        print("\nDiverse sample manifest not found; sample audit skipped.")

    print("\nAudit only. No images, labels, or trained models were modified.")


if __name__ == "__main__":
    main()
