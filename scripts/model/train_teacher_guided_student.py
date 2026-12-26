from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import json

import numpy as np
import tensorflow as tf
import tf_keras as keras
from PIL import Image

import benchmark_pretrained_teacher as teacher
import evaluate_fresh_coco_24px as evaluator
import compare_float_int8_validation as compare
import train_fresh_coco_24px as gt_helpers
from train_single_slot_detector import build_model
from train_diverse_160_giou import giou_detection_loss
from grid_target_utils import GRID_ROWS, GRID_COLS, VALUES_PER_SLOT


ROOT = Path(__file__).resolve().parents[2]
FRESH = ROOT / "dataset/coco_person_fresh/processed"
HARDNEG = ROOT / "dataset/coco_person_hardneg/processed"
RUN = ROOT / "runs/teacher_guided_student_24px_v2"

TEACHER_MODEL = ROOT / "models/pretrained/efficientdet_lite0.tflite"
CACHE = RUN / "teacher_targets_v1.npz"
MODEL_OUT = RUN / "teacher_guided_person_detector.h5"
BEST_WEIGHTS = RUN / "best.weights.h5"
METRICS_OUT = RUN / "validation_metrics.json"

MIN_HEIGHT_PX = 24
TEACHER_MATCH_SCORE = 0.40
TEACHER_MATCH_IOU = 0.30
PSEUDO_SCORE = 0.55
PSEUDO_MAX_GT_IOU = 0.10
TEACHER_BOX_WEIGHT = 0.10
EPOCHS = 35
BATCH_SIZE = 8
LEARNING_RATE = 5e-4
CACHE_VERSION = 2


def records_for(dataset, split):
    images_dir = dataset / "images" / split
    labels_dir = dataset / "labels" / split

    images = {p.stem: p for p in images_dir.glob("*.png")}
    labels = {p.stem: p for p in labels_dir.glob("*.txt")}

    if not images or set(images) != set(labels):
        raise RuntimeError(
            f"Image/label mismatch for {dataset} split={split}. "
            f"Images={len(images)}, labels={len(labels)}"
        )

    return [
        (key, images[key], labels[key])
        for key in sorted(images)
    ]


def load_gray(path):
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.uint8)
    if arr.shape != (128, 160):
        raise ValueError(f"Unexpected image shape {arr.shape}: {path}")
    return arr


def load_x(records):
    images = [
        load_gray(image_path)[..., None].astype(np.float32) / 255.0
        for _, image_path, _ in records
    ]
    return np.stack(images).astype(np.float32)


def read_gt_boxes(label_path):
    boxes = []
    text = label_path.read_text().strip()

    if not text:
        return np.empty((0, 4), dtype=np.float32)

    for line in text.splitlines():
        cls, cx, cy, w, h = map(float, line.split())
        if cls != 0 or h * 128 < MIN_HEIGHT_PX:
            continue

        boxes.append([
            max(0.0, cx - w / 2),
            max(0.0, cy - h / 2),
            min(1.0, cx + w / 2),
            min(1.0, cy + h / 2),
        ])

    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def encode_box(box, objectness):
    x1, y1, x2, y2 = np.clip(box, 0.0, 1.0)
    if x2 <= x1 or y2 <= y1:
        return None

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1

    col = min(int(cx * GRID_COLS), GRID_COLS - 1)
    row = min(int(cy * GRID_ROWS), GRID_ROWS - 1)

    target_values = np.asarray([
        objectness,
        np.clip(cx * GRID_COLS - col, 0.0, 1.0),
        np.clip(cy * GRID_ROWS - row, 0.0, 1.0),
        w,
        h,
    ], dtype=np.float32)

    return row, col, target_values, w * h


def iou_one_to_many(box, boxes):
    return evaluator.box_iou(box, boxes)


def teacher_guided_target(gt_boxes, det_boxes, det_scores):
    """
    Preserve ground truth as authoritative.
    Keep each teacher detection linked to its assigned GT box.
    Only add high-confidence pseudo-labels to known-positive images.
    """
    target = np.zeros(
        (GRID_ROWS, GRID_COLS, VALUES_PER_SLOT), dtype=np.float32
    )
    candidates = []
    gt_to_det = {}
    used_det = set()

    eligible_dets = [
        i for i, score in enumerate(det_scores)
        if float(score) >= TEACHER_MATCH_SCORE
    ]
    eligible_dets.sort(
        key=lambda i: float(det_scores[i]), reverse=True
    )

    # Greedily assign each teacher detection to at most one GT box.
    for det_i in eligible_dets:
        if not len(gt_boxes):
            break

        overlaps = iou_one_to_many(det_boxes[det_i], gt_boxes)
        available = [
            i for i in range(len(gt_boxes)) if i not in gt_to_det
        ]
        if not available:
            break

        best_gt = max(available, key=lambda i: float(overlaps[i]))
        if float(overlaps[best_gt]) < TEACHER_MATCH_IOU:
            continue

        gt_to_det[best_gt] = det_i
        used_det.add(det_i)

    # Ground-truth objectness remains exactly 1.0.
    # Blend only with the teacher box assigned to this particular GT.
    for gt_i, gt_box in enumerate(gt_boxes):
        final_box = gt_box.copy()
        det_i = gt_to_det.get(gt_i)

        if det_i is not None:
            final_box = (
                (1.0 - TEACHER_BOX_WEIGHT) * gt_box
                + TEACHER_BOX_WEIGHT * det_boxes[det_i]
            )

        encoded = encode_box(final_box, 1.0)
        if encoded is not None:
            row, col, values, area = encoded
            candidates.append((2, area, row, col, values))

    # Do not introduce pseudo-positives into known-negative images.
    if len(gt_boxes):
        for det_i in eligible_dets:
            score = float(det_scores[det_i])
            if det_i in used_det or score < PSEUDO_SCORE:
                continue

            overlaps = iou_one_to_many(det_boxes[det_i], gt_boxes)
            if len(overlaps) and float(np.max(overlaps)) >= PSEUDO_MAX_GT_IOU:
                continue

            encoded = encode_box(det_boxes[det_i], score)
            if encoded is not None:
                row, col, values, area = encoded
                candidates.append((1, area, row, col, values))

    # Preserve one box per cell; ground truth takes priority.
    candidates.sort(
        key=lambda item: (item[0], item[1], float(item[4][0])),
        reverse=True,
    )

    occupied = set()
    collisions = 0
    for priority, area, row, col, values in candidates:
        if (row, col) in occupied:
            collisions += 1
            continue
        occupied.add((row, col))
        target[row, col] = values

    return target, {
        "gt_boxes": int(len(gt_boxes)),
        "matched_teacher_boxes": int(len(gt_to_det)),
        "teacher_pseudo_candidates": int(sum(c[0] == 1 for c in candidates)),
        "retained_boxes": int(len(occupied)),
        "cell_collisions": int(collisions),
    }


def build_teacher_targets(records, interpreter):
    ids = [r[0] for r in records]

    if CACHE.exists():
        try:
            with np.load(CACHE, allow_pickle=False) as data:
                valid = (
                    int(data["cache_version"].item()) == CACHE_VERSION
                    and data["image_ids"].tolist() == ids
                    and data["targets"].shape
                        == (len(ids), GRID_ROWS, GRID_COLS, VALUES_PER_SLOT)
                )
                if valid:
                    print("Using cached teacher-guided targets:", CACHE)
                    return data["targets"].astype(np.float32)
        except Exception as exc:
            print("Ignoring unusable target cache:", exc)

    all_targets = []
    totals = {
        "images": 0,
        "images_with_gt": 0,
        "gt_boxes": 0,
        "matched_teacher_boxes": 0,
        "teacher_pseudo_candidates": 0,
        "retained_boxes": 0,
        "cell_collisions": 0,
    }

    for index, (image_id, image_path, label_path) in enumerate(records, 1):
        gray = load_gray(image_path)
        gt_boxes = read_gt_boxes(label_path)

        if len(gt_boxes) == 0:
            # Known negatives remain negative; do not copy teacher false alarms.
            target = np.zeros(
                (GRID_ROWS, GRID_COLS, VALUES_PER_SLOT), dtype=np.float32
            )
            stats = {
                "gt_boxes": 0,
                "matched_teacher_boxes": 0,
                "teacher_pseudo_candidates": 0,
                "retained_boxes": 0,
                "cell_collisions": 0,
            }
        else:
            with redirect_stdout(StringIO()):
                det_boxes, det_scores, _ = teacher.get_teacher_outputs(
                    interpreter, gray
                )
            keep = np.asarray(det_scores) >= TEACHER_MATCH_SCORE
            det_boxes = np.asarray(det_boxes, dtype=np.float32)[keep]
            det_scores = np.asarray(det_scores, dtype=np.float32)[keep]

            target, stats = teacher_guided_target(
                gt_boxes, det_boxes, det_scores
            )

        all_targets.append(target)
        totals["images"] += 1
        if len(gt_boxes):
            totals["images_with_gt"] += 1
        for key in (
            "gt_boxes", "matched_teacher_boxes",
            "teacher_pseudo_candidates", "retained_boxes", "cell_collisions"
        ):
            totals[key] += stats[key]

        if index % 100 == 0 or index == len(records):
            print(f"Teacher targets: {index}/{len(records)} images")

    targets = np.stack(all_targets).astype(np.float32)
    RUN.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE,
        cache_version=np.asarray(CACHE_VERSION, dtype=np.int32),
        image_ids=np.asarray(ids),
        targets=targets,
    )
    (RUN / "target_generation_summary.json").write_text(
        json.dumps(totals, indent=2)
    )
    print("Target-generation summary:", json.dumps(totals, indent=2))
    print("Saved target cache:", CACHE)
    return targets


def main():
    np.random.seed(48)
    tf.random.set_seed(48)
    RUN.mkdir(parents=True, exist_ok=True)

    train_dataset = (
        HARDNEG if (HARDNEG / "images/train").is_dir() else FRESH
    )
    train_records = records_for(train_dataset, "train")
    print("Training dataset:", train_dataset)
    print("Training images:", len(train_records))

    if not TEACHER_MODEL.exists():
        teacher.ensure_teacher_model()
    if not TEACHER_MODEL.is_file():
        raise FileNotFoundError(f"Teacher model not found: {TEACHER_MODEL}")

    teacher_interpreter = tf.lite.Interpreter(
        model_path=str(TEACHER_MODEL)
    )
    teacher_interpreter.allocate_tensors()

    x_train = load_x(train_records)
    y_train = build_teacher_targets(train_records, teacher_interpreter)
    del teacher_interpreter

    # Use original ground-truth targets for validation, not teacher pseudo-labels.
    val_records = records_for(FRESH, "val")
    val_ids = [r[0] for r in val_records]
    x_val = load_x(val_records)
    y_val = np.stack([
        gt_helpers.encode_visible_targets(label_path)[0]
        for _, _, label_path in val_records
    ]).astype(np.float32)

    print("\nTraining input:", x_train.shape)
    print("Training targets:", y_train.shape)
    print("Validation input:", x_val.shape)
    print("Validation targets:", y_val.shape)

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.legacy.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=giou_detection_loss,
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_WEIGHTS),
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
        keras.callbacks.CSVLogger(str(RUN / "history.csv")),
    ]

    print("\nStarting teacher-guided training...")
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

    if BEST_WEIGHTS.exists():
        model.load_weights(str(BEST_WEIGHTS))
    model.save(str(MODEL_OUT), include_optimizer=False)

    # Evaluate with the same decoder and metric function as the previous run.
    eval_images, ground_truth = evaluator.load_validation_data()
    image_ids = sorted(eval_images)
    eval_x = np.stack([eval_images[k] for k in image_ids]).astype(np.float32)

    raw_predictions = model.predict(eval_x, batch_size=8, verbose=1)
    predictions = {
        image_id: evaluator.decode_and_nms(raw)
        for image_id, raw in zip(image_ids, raw_predictions)
    }
    metrics = compare.calculate_metrics(
        predictions, ground_truth, image_ids
    )

    baseline_path = (
        ROOT / "runs/colibry_student_compile"
        / "float_vs_int8_validation.json"
    )
    baseline = None
    if baseline_path.exists():
        old = json.loads(baseline_path.read_text())
        baseline = old.get("float", {})

    summary = {
        "training_dataset": str(train_dataset),
        "training_images": len(train_records),
        "validation_images": len(image_ids),
        "epochs_completed": len(history.history["loss"]),
        "best_validation_loss": float(min(history.history["val_loss"])),
        "parameters": int(model.count_params()),
        "model_path": str(MODEL_OUT),
        "teacher_match_score": TEACHER_MATCH_SCORE,
        "pseudo_label_score": PSEUDO_SCORE,
        "metrics": metrics,
        "previous_float_baseline": baseline,
        "note": (
            "Validation uses held-out GT, the existing decoder and the same "
            "AP50/precision/recall implementation as the previous comparison. "
            "A better validation loss does not guarantee better detection AP."
        ),
    }

    METRICS_OUT.write_text(json.dumps(summary, indent=2))
    print("\n===== TEACHER-GUIDED STUDENT RESULTS =====")
    print(json.dumps(summary, indent=2))
    print("\nSaved model:", MODEL_OUT)
    print("Saved metrics:", METRICS_OUT)


if __name__ == "__main__":
    main()
