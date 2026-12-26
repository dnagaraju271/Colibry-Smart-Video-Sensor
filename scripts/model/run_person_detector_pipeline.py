#!/usr/bin/env python3
"""Run the expanded person-detector experiment end-to-end.

Stages:
  1. Prepare 600 additional COCO hard-negative training images (if needed).
  2. Create a separate trainer using the original GIoU loss.
  3. Train using the expanded training set.
  4. Run detection evaluation and a confidence-threshold sweep.
  5. Run score diagnostics and create the six-image visualization.
  6. Compare metrics with the existing fresh-COCO baseline.

This script refuses to overwrite the output directory of a previous run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "scripts/model"
DATASET_DIR = ROOT / "dataset/coco_person_hardneg"
PROCESSED_DIR = DATASET_DIR / "processed"
DATASET_SUMMARY = DATASET_DIR / "preparation_summary.json"
RUN_NAME = "fresh_coco_hardneg_expanded_training"
RUN_DIR = ROOT / "runs" / RUN_NAME

GENERATED = {
    "train": MODEL_DIR / "_auto_train_hardneg_expanded.py",
    "evaluate": MODEL_DIR / "_auto_eval_hardneg_expanded.py",
    "sweep": MODEL_DIR / "_auto_sweep_hardneg_expanded.py",
    "diagnose": MODEL_DIR / "_auto_diag_hardneg_expanded.py",
    "visualize": MODEL_DIR / "_auto_visualize_hardneg_expanded.py",
}


def log(message: str) -> None:
    print(f"\n{'=' * 76}\n{message}\n{'=' * 76}", flush=True)


def run(label: str, script: Path) -> None:
    if not script.exists():
        raise FileNotFoundError(f"Required script not found: {script}")
    log(label)
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)


def replace_required(text: str, old: str, new: str, *, minimum: int = 1) -> str:
    count = text.count(old)
    if count < minimum:
        raise RuntimeError(
            f"Safe script generation stopped: expected at least {minimum} "
            f"occurrence(s) of {old!r}, found {count}."
        )
    return text.replace(old, new)


def generate_script(source_name: str, destination: Path, replacements: list[tuple[str, str, int]]) -> None:
    source = MODEL_DIR / source_name
    if not source.exists():
        raise FileNotFoundError(f"Required source script not found: {source}")

    text = source.read_text()
    for old, new, minimum in replacements:
        text = replace_required(text, old, new, minimum=minimum)

    # Check syntax before writing the generated script.
    compile(text, str(destination), "exec")
    destination.write_text(text)
    print(f"Generated: {destination.relative_to(ROOT)}")


def prepare_negative_dataset() -> None:
    """Create the expanded dataset directly; no separate helper is needed."""
    import csv
    import random
    import shutil
    import time
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from urllib.request import Request, urlopen

    import ijson
    from PIL import Image

    source = ROOT / "dataset/coco_person_fresh"
    annotations = (
        ROOT / "dataset/downloads/coco2017/annotations/instances_train2017.json"
    )
    cache = ROOT / "dataset/downloads/coco2017/individual_train_images"
    extra_count = 600
    min_height_px = 24
    seed = 20261013

    if not (source / "manifest.csv").exists():
        raise FileNotFoundError(f"Fresh COCO manifest not found: {source / 'manifest.csv'}")
    if not annotations.exists():
        raise FileNotFoundError(
            f"COCO annotations not found: {annotations}. Prepare the fresh COCO dataset first."
        )

    with (source / "manifest.csv").open(newline="") as handle:
        old_manifest = list(csv.DictReader(handle))
    used_ids = {int(row["image_id"]) for row in old_manifest}
    print("Existing image IDs to exclude:", len(used_ids), flush=True)

    image_info = {}
    print("Reading COCO metadata...", flush=True)
    with annotations.open("rb") as handle:
        for item in ijson.items(handle, "images.item"):
            image_info[int(item["id"])] = item

    eligible_person_ids = set()
    crowd_person_ids = set()
    print("Identifying background candidates...", flush=True)
    with annotations.open("rb") as handle:
        for ann in ijson.items(handle, "annotations.item"):
            if int(ann.get("category_id", -1)) != 1:
                continue
            image_id = int(ann["image_id"])
            info = image_info.get(image_id)
            if info is None:
                continue
            if ann.get("iscrowd", 0):
                crowd_person_ids.add(image_id)
                continue

            x, y, width, height = map(float, ann["bbox"])
            image_width = float(info["width"])
            image_height = float(info["height"])
            if min(width, height, image_width, image_height) <= 0:
                continue
            y1 = max(0.0, y) / image_height
            y2 = min(image_height, y + height) / image_height
            if (y2 - y1) * 128 >= min_height_px:
                eligible_person_ids.add(image_id)

    candidates = [
        image_id for image_id in image_info
        if image_id not in used_ids
        and image_id not in eligible_person_ids
        and image_id not in crowd_person_ids
    ]
    random.Random(seed).shuffle(candidates)
    if len(candidates) < extra_count:
        raise RuntimeError(f"Only {len(candidates)} usable background candidates found.")
    selected = candidates[:extra_count]
    print("Selected new background images:", len(selected), flush=True)

    # Copy the existing processed data, preserving its validation split exactly.
    shutil.copytree(source / "processed", PROCESSED_DIR)
    cache.mkdir(parents=True, exist_ok=True)

    def prepare_one(image_id: int):
        info = image_info[image_id]
        filename = info["file_name"]
        cached_path = cache / filename
        out_image = PROCESSED_DIR / "images/train" / f"{image_id:012d}.png"
        out_label = PROCESSED_DIR / "labels/train" / f"{image_id:012d}.txt"
        last_error = None

        for attempt in range(4):
            try:
                if not cached_path.exists() or cached_path.stat().st_size < 1000:
                    request = Request(
                        f"http://images.cocodataset.org/train2017/{filename}",
                        headers={"User-Agent": "ColibryPersonDetector/1.0"},
                    )
                    with urlopen(request, timeout=60) as response:
                        data = response.read()
                    if len(data) < 1000:
                        raise RuntimeError("Downloaded file is unexpectedly small")
                    temporary = cached_path.with_suffix(cached_path.suffix + ".part")
                    temporary.write_bytes(data)
                    temporary.replace(cached_path)

                with Image.open(cached_path) as image:
                    image.convert("L").resize(
                        (160, 128), Image.Resampling.BILINEAR
                    ).save(out_image, format="PNG")
                # These images contain no COCO person box >= 24 pixels high.
                out_label.write_text("")
                return None
            except Exception as exc:
                last_error = exc
                time.sleep(attempt + 1)
        return f"{filename}: {last_error}"

    errors = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(prepare_one, image_id) for image_id in selected]
        for completed, future in enumerate(as_completed(futures), 1):
            error = future.result()
            if error:
                errors.append(error)
            if completed % 50 == 0 or completed == len(selected):
                print(f"Prepared {completed}/{len(selected)} additional images", flush=True)

    if errors:
        print("First image preparation errors:", *errors[:10], sep="\n - ", flush=True)
        raise RuntimeError(
            "Dataset preparation incomplete. The output directory has been left for inspection."
        )

    manifest_path = DATASET_DIR / "manifest.csv"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_id", "split", "file_name", "eligible_boxes"],
        )
        writer.writeheader()
        writer.writerows(old_manifest)
        for image_id in selected:
            writer.writerow({
                "image_id": f"{image_id:012d}",
                "split": "train",
                "file_name": image_info[image_id]["file_name"],
                "eligible_boxes": 0,
            })

    summary = {
        "new_training_negative_images": len(selected),
        "training_images_total": len(list((PROCESSED_DIR / "images/train").glob("*.png"))),
        "validation_images": len(list((PROCESSED_DIR / "images/val").glob("*.png"))),
        "minimum_person_height_px": min_height_px,
        "validation_set_copied_unchanged": True,
        "dataset": str(DATASET_DIR),
    }
    DATASET_SUMMARY.write_text(json.dumps(summary, indent=2))
    log("HARD-NEGATIVE DATASET READY")
    print(json.dumps(summary, indent=2), flush=True)


def validate_dataset() -> None:
    if not DATASET_SUMMARY.exists():
        raise RuntimeError(
            f"Dataset preparation summary is missing: {DATASET_SUMMARY}"
        )

    expected = {"train": 1980, "val": 300}
    for split, expected_count in expected.items():
        image_dir = PROCESSED_DIR / "images" / split
        label_dir = PROCESSED_DIR / "labels" / split
        images = {p.stem for p in image_dir.glob("*.png")}
        labels = {p.stem for p in label_dir.glob("*.txt")}

        if len(images) != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} {split} images, found {len(images)}. "
                "Dataset may be incomplete; training was not started."
            )
        if images != labels:
            raise RuntimeError(
                f"Image/label ID mismatch in split {split}: "
                f"{len(images - labels)} missing labels and "
                f"{len(labels - images)} extra labels."
            )

    print("Dataset check passed: 1,980 training and 300 validation images.")
    print("Image/label IDs match for both splits.")


def create_scripts() -> None:
    # Training: keep original GIoU loss; change only dataset and output paths.
    train_replacements = [
        (
            "dataset/coco_person_fresh/processed",
            "dataset/coco_person_hardneg/processed",
            1,
        ),
        (
            "runs/fresh_coco_24px_training",
            f"runs/{RUN_NAME}",
            1,
        ),
    ]
    # The manifest path may still be declared even though the current loader
    # scans the processed image/label directories directly.
    manifest_old = "dataset/coco_person_fresh/manifest.csv"
    manifest_new = "dataset/coco_person_hardneg/manifest.csv"
    train_source = (MODEL_DIR / "train_fresh_coco_24px.py").read_text()
    if manifest_old in train_source:
        train_replacements.append((manifest_old, manifest_new, 1))
    generate_script(
        "train_fresh_coco_24px.py", GENERATED["train"], train_replacements
    )

    # Evaluator saves the main validation_metrics.json in the new run folder.
    common_eval_replacements = [
        (
            "dataset/coco_person_fresh/processed",
            "dataset/coco_person_hardneg/processed",
            1,
        ),
        (
            "runs/fresh_coco_24px_training",
            f"runs/{RUN_NAME}",
            2,
        ),
    ]
    generate_script(
        "evaluate_fresh_coco_24px.py",
        GENERATED["evaluate"],
        common_eval_replacements,
    )

    # Confidence sweep uses the same validation set and writes to a subfolder.
    generate_script(
        "sweep_fresh_confidence.py",
        GENERATED["sweep"],
        [
            (
                "dataset/coco_person_fresh/processed",
                "dataset/coco_person_hardneg/processed",
                1,
            ),
            (
                "runs/fresh_coco_24px_training",
                f"runs/{RUN_NAME}",
                2,
            ),
        ],
    )

    # Diagnostics and visualization import the generated evaluator so they use
    # the same held-out validation split and model path as this run.
    diagnose_source = (MODEL_DIR / "diagnose_fresh_scores.py").read_text()
    if "import evaluate_fresh_coco_24px as evaluator" not in diagnose_source:
        raise RuntimeError("Could not safely update the score diagnostic import.")
    generate_script(
        "diagnose_fresh_scores.py",
        GENERATED["diagnose"],
        [
            (
                '"runs/fresh_coco_24px_training"',
                f'"runs/{RUN_NAME}"',
                2,
            ),
            (
                "import evaluate_fresh_coco_24px as evaluator",
                "import _auto_eval_hardneg_expanded as evaluator",
                1,
            ),
        ],
    )

    visualization_source = (MODEL_DIR / "visualize_fresh_predictions.py").read_text()
    if "import evaluate_fresh_coco_24px as evaluator" not in visualization_source:
        raise RuntimeError("Could not safely update the visualization import.")
    generate_script(
        "visualize_fresh_predictions.py",
        GENERATED["visualize"],
        [
            (
                '"runs/fresh_coco_24px_training',
                f'"runs/{RUN_NAME}',
                2,
            ),
            (
                "import evaluate_fresh_coco_24px as evaluator",
                "import _auto_eval_hardneg_expanded as evaluator",
                1,
            ),
        ],
    )


def print_comparison() -> None:
    result_path = RUN_DIR / "validation_metrics.json"
    baseline_path = ROOT / "runs/fresh_coco_24px_training/validation_metrics.json"
    if not result_path.exists():
        print(f"New metrics not found: {result_path}")
        return

    new = json.loads(result_path.read_text())
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None

    keys = [
        ("AP50", "ap50_101_point_interpolation"),
        ("Precision @ 0.25", "precision_at_confidence_threshold"),
        ("Recall @ 0.25", "recall_at_confidence_threshold"),
        ("True positives", "true_positives_at_threshold"),
        ("False positives", "false_positives_at_threshold"),
        ("False negatives", "false_negatives_at_threshold"),
    ]

    log("FINAL COMPARISON — SAME FRESH VALIDATION SPLIT")
    print(f"{'Metric':<24} {'Original':>16} {'Expanded hard-neg':>20}")
    for label, key in keys:
        old_value = "n/a" if baseline is None else baseline.get(key, "n/a")
        new_value = new.get(key, "n/a")
        if isinstance(old_value, float):
            old_value = f"{old_value:.4f}"
        if isinstance(new_value, float):
            new_value = f"{new_value:.4f}"
        print(f"{label:<24} {str(old_value):>16} {str(new_value):>20}")


def main() -> None:
    if not MODEL_DIR.exists():
        raise SystemExit(f"Run this script from inside your project: {MODEL_DIR}")

    # Do not accidentally overwrite a previous experiment.
    if RUN_DIR.exists():
        raise SystemExit(
            f"Output directory already exists: {RUN_DIR}\n"
            "To protect previous results, this run stopped before training. "
            "Review or rename that directory if you intentionally want a new run."
        )

    if DATASET_SUMMARY.exists():
        log("EXISTING HARD-NEGATIVE DATASET FOUND — SKIPPING DOWNLOAD")
    else:
        if DATASET_DIR.exists():
            raise SystemExit(
                f"Dataset directory exists but its completion summary is missing: {DATASET_DIR}\n"
                "It may be incomplete. Inspect it before retrying preparation."
            )
        log("PREPARE DATASET — ADD 600 NEW BACKGROUND IMAGES")
        prepare_negative_dataset()

    validate_dataset()
    create_scripts()

    run("TRAIN — ORIGINAL GIoU LOSS WITH EXPANDED DATA", GENERATED["train"])
    model_path = RUN_DIR / "visible_person_detector.h5"
    if not model_path.exists():
        raise RuntimeError(f"Training returned without creating {model_path}")

    run("DETECTION EVALUATION", GENERATED["evaluate"])
    run("CONFIDENCE THRESHOLD SWEEP", GENERATED["sweep"])
    run("OBJECTNESS SCORE DIAGNOSTICS", GENERATED["diagnose"])
    run("CREATE SIX-IMAGE VISUALIZATION", GENERATED["visualize"])
    print_comparison()

    log("PIPELINE COMPLETE")
    print("Model:", model_path)
    print("Metrics:", RUN_DIR / "validation_metrics.json")
    print("Threshold sweep:", RUN_DIR / "confidence_sweep/threshold_sweep.json")
    print("Score diagnostics:", RUN_DIR / "score_diagnostics.json")
    print("Visualization:", RUN_DIR / "visualizations/visible_person_examples.png")


if __name__ == "__main__":
    main()
