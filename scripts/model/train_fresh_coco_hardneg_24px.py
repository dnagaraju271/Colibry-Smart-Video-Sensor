from pathlib import Path
import csv
import json

import numpy as np
import tensorflow as tf
import tf_keras as keras
from PIL import Image

from grid_target_utils import GRID_ROWS, GRID_COLS, VALUES_PER_SLOT
from train_single_slot_detector import build_model
from train_fresh_hardneg_loss import hard_negative_giou_detection_loss

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_fresh/processed"
MANIFEST = ROOT / "dataset/coco_person_fresh/manifest.csv"
RUN_DIR = ROOT / "runs/fresh_coco_hardneg_24px_training"

MIN_HEIGHT_PX = 24
EPOCHS = 40
BATCH_SIZE = 8
LEARNING_RATE = 1e-3


def encode_visible_targets(label_path):
    # Only people at least 24 pixels tall become positive targets.
    cells = {}
    original_boxes = 0
    ignored_small = 0

    content = label_path.read_text().strip()

    if content:
        for line_number, line in enumerate(content.splitlines(), start=1):
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(
                    f"{label_path}:{line_number}: expected 5 values"
                )

            cls, cx, cy, width, height = map(float, parts)

            if cls != 0:
                raise ValueError(
                    f"{label_path}:{line_number}: expected person class 0"
                )

            if not np.isfinite([cx, cy, width, height]).all():
                raise ValueError(f"Invalid values in {label_path}")

            if not (
                0 <= cx <= 1 and 0 <= cy <= 1
                and 0 < width <= 1 and 0 < height <= 1
            ):
                raise ValueError(f"Invalid box in {label_path}")

            original_boxes += 1
            height_px = height * 128

            if height_px < MIN_HEIGHT_PX:
                ignored_small += 1
                continue

            col = min(int(cx * GRID_COLS), GRID_COLS - 1)
            row = min(int(cy * GRID_ROWS), GRID_ROWS - 1)
            area = width * height

            cells.setdefault((row, col), []).append(
                (area, cx, cy, width, height)
            )

    target = np.zeros(
        (GRID_ROWS, GRID_COLS, VALUES_PER_SLOT),
        dtype=np.float32,
    )

    eligible_boxes = sum(len(v) for v in cells.values())
    collision_drops = sum(max(0, len(v) - 1) for v in cells.values())

    # For a one-slot cell, keep the largest eligible person box.
    for (row, col), boxes in cells.items():
        boxes.sort(key=lambda b: (-b[0], b[2], b[1]))
        _, cx, cy, width, height = boxes[0]

        target[row, col] = (
            1.0,
            cx * GRID_COLS - col,
            cy * GRID_ROWS - row,
            width,
            height,
        )

    kept_boxes = len(cells)

    return target, {
        "original_boxes": original_boxes,
        "ignored_small": ignored_small,
        "eligible_before_collisions": eligible_boxes,
        "collision_drops": collision_drops,
        "retained_boxes": kept_boxes,
    }


def load_records(records, split_name):
    images, targets = [], []
    totals = {
        "original_boxes": 0,
        "ignored_small": 0,
        "eligible_before_collisions": 0,
        "collision_drops": 0,
        "retained_boxes": 0,
    }

    for image_id, image_path, label_path in records:
        with Image.open(image_path) as im:
            pixels = np.asarray(im.convert("L"), dtype=np.uint8)

        if pixels.shape != (128, 160):
            raise ValueError(
                f"{image_id}: expected (128, 160), got {pixels.shape}"
            )

        target, stats = encode_visible_targets(label_path)

        images.append(pixels[..., None].astype(np.float32) / 255.0)
        targets.append(target)

        for key in totals:
            totals[key] += stats[key]

    x = np.stack(images).astype(np.float32)
    y = np.stack(targets).astype(np.float32)

    print(f"\n=== {split_name.upper()} DATA ===")
    print("Images:", len(x))
    print("Image shape:", x.shape)
    print("Target shape:", y.shape)
    print("Original person boxes:", totals["original_boxes"])
    print("Small boxes excluded:", totals["ignored_small"])
    print("Eligible boxes before grid collisions:",
          totals["eligible_before_collisions"])
    print("Boxes lost to same-cell collisions:", totals["collision_drops"])
    print("Positive boxes retained:", totals["retained_boxes"])
    print("Images with at least one target:",
          int(np.sum(y[..., 0].sum(axis=(1, 2)) > 0)))

    return x, y, totals


def load_training_records():
    image_dir = DATASET / "images/train"
    label_dir = DATASET / "labels/train"

    images = {p.stem: p for p in image_dir.glob("*.png")}
    labels = {p.stem: p for p in label_dir.glob("*.txt")}

    if not images:
        raise RuntimeError(f"No training images found in {image_dir}")

    if set(images) != set(labels):
        missing_labels = sorted(set(images) - set(labels))[:10]
        missing_images = sorted(set(labels) - set(images)[:10])
        raise RuntimeError(
            "Training image/label IDs do not match. "
            f"Missing labels examples: {missing_labels}; "
            f"missing images examples: {missing_images}"
        )

    records = [
        (image_id, images[image_id], labels[image_id])
        for image_id in sorted(images)
    ]

    print(f"Fresh training dataset: {len(records)} images")
    return records


def load_validation_records():
    image_dir = DATASET / "images/val"
    label_dir = DATASET / "labels/val"

    images = {p.stem: p for p in image_dir.glob("*.png")}
    labels = {p.stem: p for p in label_dir.glob("*.txt")}

    if set(images) != set(labels):
        raise RuntimeError("Validation image/label IDs do not match.")

    return [
        (image_id, images[image_id], labels[image_id])
        for image_id in sorted(images)
    ]


def main():
    np.random.seed(48)
    tf.random.set_seed(48)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    x_train, y_train, train_stats = load_records(
        load_training_records(), "training"
    )
    x_val, y_val, val_stats = load_records(
        load_validation_records(), "validation"
    )

    model = build_model()

    expected_output = (None, GRID_ROWS, GRID_COLS, VALUES_PER_SLOT)
    if model.output_shape != expected_output:
        raise ValueError(
            f"Expected {expected_output}, got {model.output_shape}"
        )

    print("\nModel input:", model.input_shape)
    print("Model output:", model.output_shape)
    print("Parameters:", model.count_params())
    print("Minimum person height:", MIN_HEIGHT_PX, "pixels")

    model.compile(
        optimizer=keras.optimizers.legacy.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=hard_negative_giou_detection_loss,
    )

    best_weights = RUN_DIR / "best.weights.h5"
    history_path = RUN_DIR / "history.csv"
    model_path = RUN_DIR / "visible_person_detector.h5"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(history_path)),
    ]

    print("\nStarting visibility-aware training...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    if not best_weights.exists():
        raise RuntimeError("No best checkpoint was created.")

    model.load_weights(str(best_weights))
    model.save(str(model_path), include_optimizer=False)

    summary = {
        "min_person_height_px": MIN_HEIGHT_PX,
        "training_images": len(x_train),
        "validation_images": len(x_val),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "best_validation_loss": float(min(history.history["val_loss"])),
        "training_target_stats": train_stats,
        "validation_target_stats": val_stats,
        "parameters": int(model.count_params()),
        "model_path": str(model_path),
        "note": (
            "Validation loss is not detection AP. Evaluate predictions "
            "using ground truth filtered to the same height threshold."
        ),
    }

    (RUN_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n=== VISIBLE PERSON TRAINING COMPLETE ===")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
