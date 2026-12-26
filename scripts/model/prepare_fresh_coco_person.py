from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen
from zipfile import ZipFile
from collections import defaultdict
import csv
import ijson
import random
import re
import shutil
import sys
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FRESH_ROOT = ROOT / "dataset/coco_person_fresh"
PROCESSED = FRESH_ROOT / "processed"
RAW_ROOT = ROOT / "dataset/downloads/coco2017"
ANNOTATIONS_ZIP = RAW_ROOT / "annotations_trainval2017.zip"
ANNOTATIONS_JSON = RAW_ROOT / "annotations/instances_train2017.json"
MANIFEST = FRESH_ROOT / "manifest.csv"

ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/"
    "annotations_trainval2017.zip"
)
IMAGE_BASE_URL = "http://images.cocodataset.org/train2017"

MIN_HEIGHT_PX = 24
IMAGE_WIDTH = 160
IMAGE_HEIGHT = 128

TRAIN_POSITIVE = 1200
TRAIN_NEGATIVE = 180
VAL_POSITIVE = 250
VAL_NEGATIVE = 50

SEED = 20261013
WORKERS = 8


def download_file(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    print(f"Downloading: {url}")
    request = Request(url, headers={"User-Agent": "ColibryPersonDetector/1.0"})

    with urlopen(request, timeout=120) as response, temporary.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)

    temporary.replace(destination)


def prepare_annotations():
    if ANNOTATIONS_JSON.exists():
        return

    if not ANNOTATIONS_ZIP.exists():
        download_file(ANNOTATIONS_URL, ANNOTATIONS_ZIP)

    ANNOTATIONS_JSON.parent.mkdir(parents=True, exist_ok=True)
    member = "annotations/instances_train2017.json"

    print("Extracting COCO training annotations; this may take a while...")
    with ZipFile(ANNOTATIONS_ZIP) as archive:
        with archive.open(member) as source, ANNOTATIONS_JSON.open("wb") as out:
            shutil.copyfileobj(source, out)

    print("Annotation file ready:", ANNOTATIONS_JSON)


def get_excluded_ids():
    excluded = set()

    old_images = (
        ROOT / "dataset/coco_person_1000/processed/images"
    )
    if old_images.exists():
        for path in old_images.rglob("*"):
            if path.is_file() and path.suffix.lower() in {
                ".png", ".jpg", ".jpeg"
            } and path.stem.isdigit():
                excluded.add(int(path.stem))

    # Also inspect the old manifest in case some original files
    # are not present in the processed image directories.
    old_manifest = ROOT / "dataset/coco_person_1000/manifest.csv"
    if old_manifest.exists():
        with old_manifest.open(newline="") as handle:
            for row in csv.DictReader(handle):
                for value in row.values():
                    for match in re.findall(r"(?<!\d)\d{12}(?!\d)", str(value)):
                        excluded.add(int(match))

    return excluded


def main():
    if MANIFEST.exists():
        print("Fresh dataset manifest already exists:", MANIFEST)
        print("Not overwriting it. Inspect the existing dataset first.")
        return

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    prepare_annotations()

    excluded_ids = get_excluded_ids()
    print(f"Existing image IDs to exclude: {len(excluded_ids)}")

    # Read COCO image metadata without loading the entire JSON into memory.
    image_info = {}
    print("Reading image metadata...")
    with ANNOTATIONS_JSON.open("rb") as handle:
        for item in ijson.items(handle, "images.item"):
            image_info[int(item["id"])] = {
                "file_name": item["file_name"],
                "width": int(item["width"]),
                "height": int(item["height"]),
            }

    # Keep only non-crowd person boxes tall enough after resizing.
    eligible_boxes = defaultdict(list)
    crowd_person_ids = set()

    print("Reading person annotations and applying the 24-pixel rule...")
    with ANNOTATIONS_JSON.open("rb") as handle:
        for ann in ijson.items(handle, "annotations.item"):
            if int(ann.get("category_id", -1)) != 1:
                continue

            image_id = int(ann["image_id"])

            if ann.get("iscrowd", 0):
                crowd_person_ids.add(image_id)
                continue

            info = image_info.get(image_id)
            if info is None:
                continue

            width = info["width"]
            height = info["height"]
            x, y, w, h = map(float, ann["bbox"])

            if width <= 0 or height <= 0 or w <= 0 or h <= 0:
                continue

            x1 = max(0.0, x) / width
            y1 = max(0.0, y) / height
            x2 = min(float(width), x + w) / width
            y2 = min(float(height), y + h) / height

            box_h = y2 - y1
            if box_h * IMAGE_HEIGHT < MIN_HEIGHT_PX:
                continue

            box_w = x2 - x1
            if box_w <= 0 or box_h <= 0:
                continue

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            eligible_boxes[image_id].append(
                (cx, cy, box_w, box_h)
            )

    rng = random.Random(SEED)

    # Do not reuse old IDs or images containing COCO crowd-person annotations.
    positives = [
        image_id
        for image_id, boxes in eligible_boxes.items()
        if boxes and image_id not in excluded_ids
        and image_id not in crowd_person_ids
    ]
    rng.shuffle(positives)

    required_positive = TRAIN_POSITIVE + VAL_POSITIVE
    if len(positives) < required_positive:
        raise RuntimeError(
            f"Only {len(positives)} eligible new images found; "
            f"{required_positive} are required."
        )

    train_pos = positives[:TRAIN_POSITIVE]
    val_pos = positives[TRAIN_POSITIVE:required_positive]
    selected_positive = set(train_pos) | set(val_pos)

    # Images without eligible people serve as negatives under our objective:
    # small-only person instances are intentionally treated as background.
    negatives = [
        image_id for image_id in image_info
        if image_id not in excluded_ids
        and image_id not in crowd_person_ids
        and image_id not in selected_positive
        and not eligible_boxes.get(image_id)
    ]
    rng.shuffle(negatives)

    required_negative = TRAIN_NEGATIVE + VAL_NEGATIVE
    if len(negatives) < required_negative:
        raise RuntimeError(
            f"Only {len(negatives)} usable negative images found; "
            f"{required_negative} are required."
        )

    train_neg = negatives[:TRAIN_NEGATIVE]
    val_neg = negatives[TRAIN_NEGATIVE:required_negative]

    records = []
    for split, ids in (
        ("train", train_pos + train_neg),
        ("val", val_pos + val_neg),
    ):
        for image_id in ids:
            info = image_info[image_id]
            records.append({
                "image_id": f"{image_id:012d}",
                "split": split,
                "file_name": info["file_name"],
                "eligible_boxes": len(eligible_boxes.get(image_id, [])),
            })

    # Shuffle within each split for variety; never mix train and validation.
    rng.shuffle(records)

    # Build in a separate fresh directory tree.
    if PROCESSED.exists():
        shutil.rmtree(PROCESSED)

    for split in ("train", "val"):
        (PROCESSED / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROCESSED / "labels" / split).mkdir(parents=True, exist_ok=True)

    cache = RAW_ROOT / "individual_train_images"
    cache.mkdir(parents=True, exist_ok=True)

    def process_record(record):
        filename = record["file_name"]
        image_id = record["image_id"]
        split = record["split"]

        raw_path = cache / filename
        image_path = PROCESSED / "images" / split / f"{image_id}.png"
        label_path = PROCESSED / "labels" / split / f"{image_id}.txt"

        last_error = None
        for attempt in range(4):
            try:
                if not raw_path.exists() or raw_path.stat().st_size < 1000:
                    if raw_path.exists():
                        raw_path.unlink()
                    url = f"{IMAGE_BASE_URL}/{filename}"
                    request = Request(
                        url,
                        headers={"User-Agent": "ColibryPersonDetector/1.0"},
                    )
                    with urlopen(request, timeout=60) as response:
                        data = response.read()
                    if len(data) < 1000:
                        raise RuntimeError("Downloaded image is unexpectedly small")
                    temporary = raw_path.with_suffix(raw_path.suffix + ".part")
                    temporary.write_bytes(data)
                    temporary.replace(raw_path)

                with Image.open(raw_path) as im:
                    image = im.convert("L").resize(
                        (IMAGE_WIDTH, IMAGE_HEIGHT),
                        Image.Resampling.BILINEAR,
                    )
                    image.save(image_path, format="PNG")

                boxes = eligible_boxes.get(int(image_id), [])
                lines = [
                    "0 " + " ".join(f"{v:.6f}" for v in box)
                    for box in boxes
                ]
                label_path.write_text(
                    "\n".join(lines) + ("\n" if lines else "")
                )
                return True

            except Exception as exc:
                last_error = exc
                time.sleep(1 + attempt)

        raise RuntimeError(
            f"Failed to prepare COCO image {filename}: {last_error}"
        )

    print(
        f"Preparing {len(records)} new images. "
        "Individual image downloads will run in parallel..."
    )

    errors = []
    completed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(process_record, record) for record in records]
        for future in as_completed(futures):
            try:
                future.result()
                completed += 1
                if completed % 50 == 0 or completed == len(records):
                    print(f"Prepared {completed}/{len(records)} images")
            except Exception as exc:
                errors.append(str(exc))

    if errors:
        print("Image preparation failed. First errors:")
        for err in errors[:10]:
            print(" -", err)
        raise RuntimeError(
            "Dataset preparation is incomplete. Rerun this script to retry "
            "failed downloads after fixing the reported issue."
        )

    FRESH_ROOT.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id", "split", "file_name", "eligible_boxes",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] == "val"]

    summary = {
        "source": "COCO 2017 train split; individual images downloaded",
        "old_image_ids_excluded": len(excluded_ids),
        "minimum_person_height_px": MIN_HEIGHT_PX,
        "input_size": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "train_images": len(train_records),
        "train_positive_images": sum(r["eligible_boxes"] > 0 for r in train_records),
        "train_negative_images": sum(r["eligible_boxes"] == 0 for r in train_records),
        "train_eligible_boxes": sum(r["eligible_boxes"] for r in train_records),
        "validation_images": len(val_records),
        "validation_positive_images": sum(r["eligible_boxes"] > 0 for r in val_records),
        "validation_negative_images": sum(r["eligible_boxes"] == 0 for r in val_records),
        "validation_eligible_boxes": sum(r["eligible_boxes"] for r in val_records),
        "manifest": str(MANIFEST),
        "processed_directory": str(PROCESSED),
    }

    import json
    summary_path = FRESH_ROOT / "preparation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n=== FRESH COCO DATASET READY ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("summary:", summary_path)


if __name__ == "__main__":
    main()
