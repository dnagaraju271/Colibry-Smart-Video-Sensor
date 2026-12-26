from pathlib import Path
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
RUN = ROOT / "runs/teacher_score_distilled_student_24px"

TEACHER_PATH = ROOT / "models/pretrained/efficientdet_lite0.tflite"
CACHE_PATH = RUN / "teacher_score_targets.npz"
BEST_WEIGHTS = RUN / "best.weights.h5"
MODEL_PATH = RUN / "teacher_score_distilled_person_detector.h5"
RESULT_PATH = RUN / "validation_metrics.json"

MIN_HEIGHT_PX = 24
TEACHER_SCORE_MIN = 0.05
MATCH_IOU_MIN = 0.30
DISTILL_WEIGHT = 0.5
EPOCHS = 35
BATCH_SIZE = 8
LEARNING_RATE = 5e-4
CACHE_VERSION = 1
SEED = 57


def records_for(dataset, split):
    image_dir = dataset / "images" / split
    label_dir = dataset / "labels" / split

    images = {p.stem: p for p in image_dir.glob("*.png")}
    labels = {p.stem: p for p in label_dir.glob("*.txt")}

    if not images or set(images) != set(labels):
        raise RuntimeError(
            f"Image/label mismatch: {dataset}, split={split}; "
            f"images={len(images)}, labels={len(labels)}"
        )

    return [
        (key, images[key], labels[key])
        for key in sorted(images)
    ]


def load_gray(path):
    with Image.open(path) as im:
        pixels = np.asarray(im.convert("L"), dtype=np.uint8)

    if pixels.shape != (128, 160):
        raise ValueError(f"Unexpected image dimensions: {path}, {pixels.shape}")

    return pixels


def load_x(records):
    arrays = [
        load_gray(image_path)[..., None].astype(np.float32) / 255.0
        for _, image_path, _ in records
    ]
    return np.stack(arrays).astype(np.float32)


def retained_boxes(label_path):
    # Keep the largest eligible person in each student grid cell.
    cells = {}

    content = label_path.read_text().strip()
    if content:
        for line in content.splitlines():
            cls, cx, cy, width, height = map(float, line.split())

            if cls != 0 or height * 128 < MIN_HEIGHT_PX:
                continue

            row = min(int(cy * GRID_ROWS), GRID_ROWS - 1)
            col = min(int(cx * GRID_COLS), GRID_COLS - 1)
            area = width * height
            cells.setdefault((row, col), []).append(
                (area, cx, cy, width, height)
            )

    result = []
    for (row, col), candidates in cells.items():
        candidates.sort(key=lambda b: (-b[0], b[2], b[1]))
        area, cx, cy, width, height = candidates[0]
        box = np.asarray([
            max(0.0, cx - width / 2),
            max(0.0, cy - height / 2),
            min(1.0, cx + width / 2),
            min(1.0, cy + height / 2),
        ], dtype=np.float32)

        result.append({
            "row": row,
            "col": col,
            "box": box,
        })

    return result


def make_teacher_score_map(interpreter, pixels, gt_target, label_path):
    # Start from ground truth: positives are 1; all background cells are 0.
    score_map = gt_target[..., 0].copy()
    boxes = retained_boxes(label_path)

    # Negative images remain negative; don't distill false-positive teacher boxes.
    if not boxes:
        return score_map, 0

    with __import__("contextlib").redirect_stdout(
        __import__("io").StringIO()
    ):
        teacher_boxes, teacher_scores, _ = teacher.get_teacher_outputs(
            interpreter, pixels
        )

    eligible = [
        i for i, score in enumerate(teacher_scores)
        if float(score) >= TEACHER_SCORE_MIN
    ]
    eligible.sort(
        key=lambda i: float(teacher_scores[i]), reverse=True
    )

    gt_array = np.stack([item["box"] for item in boxes])
    matched_gt = set()
    assigned_cells = set()
    matched_count = 0

    # Greedy one-to-one matching, keeping each teacher detection associated
    # with the ground-truth box it actually matched.
    for det_idx in eligible:
        overlaps = evaluator.box_iou(teacher_boxes[det_idx], gt_array)
        available = [
            i for i in range(len(boxes)) if i not in matched_gt
        ]
        if not available:
            break

        best_gt = max(available, key=lambda i: float(overlaps[i]))
        if float(overlaps[best_gt]) < MATCH_IOU_MIN:
            continue

        matched_gt.add(best_gt)
        matched_count += 1

        row = boxes[best_gt]["row"]
        col = boxes[best_gt]["col"]
        cell = (row, col)

        # The GT encoder keeps one person per cell, so assign at most one
        # teacher score to a cell. The highest-confidence match wins.
        if cell not in assigned_cells:
            score_map[row, col] = float(
                np.clip(teacher_scores[det_idx], 0.0, 1.0)
            )
            assigned_cells.add(cell)

    return score_map, matched_count


def build_or_load_targets(records):
    ids = [r[0] for r in records]

    if CACHE_PATH.is_file():
        try:
            with np.load(CACHE_PATH, allow_pickle=False) as data:
                valid = (
                    int(data["version"].item()) == CACHE_VERSION
                    and data["ids"].tolist() == ids
                    and data["gt_targets"].shape
                        == (len(ids), GRID_ROWS, GRID_COLS, VALUES_PER_SLOT)
                    and data["teacher_scores"].shape
                        == (len(ids), GRID_ROWS, GRID_COLS)
                )
                if valid:
                    print("Using cached teacher score targets:", CACHE_PATH)
                    return (
                        data["gt_targets"].astype(np.float32),
                        data["teacher_scores"].astype(np.float32),
                    )
        except Exception as exc:
            print("Ignoring invalid cache:", exc)

    if not TEACHER_PATH.is_file():
        teacher.ensure_teacher_model()
    if not TEACHER_PATH.is_file():
        raise FileNotFoundError(f"Teacher model unavailable: {TEACHER_PATH}")

    interpreter = tf.lite.Interpreter(model_path=str(TEACHER_PATH))
    interpreter.allocate_tensors()

    gt_targets = []
    score_targets = []
    total_matches = 0
    total_gt_cells = 0

    for index, (image_id, image_path, label_path) in enumerate(records, 1):
        pixels = load_gray(image_path)
        gt_target, stats = gt_helpers.encode_visible_targets(label_path)

        score_map, matches = make_teacher_score_map(
            interpreter, pixels, gt_target, label_path
        )

        gt_targets.append(gt_target)
        score_targets.append(score_map)
        total_matches += matches
        total_gt_cells += int(gt_target[..., 0].sum())

        if index % 100 == 0 or index == len(records):
            print(f"Teacher score maps: {index}/{len(records)}")

    gt_targets = np.stack(gt_targets).astype(np.float32)
    score_targets = np.stack(score_targets).astype(np.float32)

    RUN.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        version=np.asarray(CACHE_VERSION, dtype=np.int32),
        ids=np.asarray(ids),
        gt_targets=gt_targets,
        teacher_scores=score_targets,
    )

    summary = {
        "images": len(records),
        "ground_truth_positive_cells": total_gt_cells,
        "teacher_matches": total_matches,
        "matched_fraction_of_positive_cells": (
            total_matches / max(total_gt_cells, 1)
        ),
    }
    (RUN / "target_summary.json").write_text(json.dumps(summary, indent=2))
    print("Target summary:", json.dumps(summary, indent=2))
    print("Cached targets:", CACHE_PATH)

    return gt_targets, score_targets


def detection_metrics(model, x_val, image_ids, ground_truth):
    raw = model.predict(x_val, batch_size=8, verbose=0)
    predictions = {
        image_id: evaluator.decode_and_nms(output)
        for image_id, output in zip(image_ids, raw)
    }
    return compare.calculate_metrics(
        predictions, ground_truth, image_ids
    )


def main():
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    RUN.mkdir(parents=True, exist_ok=True)

    train_dataset = (
        HARDNEG if (HARDNEG / "images/train").is_dir() else FRESH
    )
    train_records = records_for(train_dataset, "train")
    print("Training dataset:", train_dataset)
    print("Training images:", len(train_records))

    x_train = load_x(train_records)
    y_train, teacher_scores = build_or_load_targets(train_records)

    # Use the established validation image list and GT evaluator.
    val_images, ground_truth = evaluator.load_validation_data()
    val_ids = sorted(val_images)
    x_val = np.stack([val_images[k] for k in val_ids]).astype(np.float32)

    print("Training input:", x_train.shape)
    print("Ground-truth targets:", y_train.shape)
    print("Teacher score maps:", teacher_scores.shape)
    print("Validation images:", len(val_ids))

    model = build_model()
    optimizer = keras.optimizers.legacy.Adam(
        learning_rate=LEARNING_RATE
    )

    @tf.function
    def train_step(batch_x, batch_gt, batch_scores):
        with tf.GradientTape() as tape:
            pred = model(batch_x, training=True)

            # Original ground-truth detection and box-localization loss.
            supervised_loss = giou_detection_loss(batch_gt, pred)

            # Teacher-guided soft confidence targets for objectness.
            object_logits = pred[..., 0]
            distill_bce = tf.nn.sigmoid_cross_entropy_with_logits(
                labels=batch_scores,
                logits=object_logits,
            )

            # Keep positive and background confidence learning balanced per image.
            positive = tf.cast(batch_gt[..., 0] > 0.5, tf.float32)
            negative = 1.0 - positive
            axes = [1, 2]

            positive_loss = (
                tf.reduce_sum(distill_bce * positive, axis=axes)
                / tf.maximum(tf.reduce_sum(positive, axis=axes), 1.0)
            )
            negative_loss = (
                tf.reduce_sum(distill_bce * negative, axis=axes)
                / tf.maximum(tf.reduce_sum(negative, axis=axes), 1.0)
            )
            distill_loss = tf.reduce_mean(
                positive_loss + negative_loss
            )

            total_loss = supervised_loss + DISTILL_WEIGHT * distill_loss

        gradients = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        return total_loss, supervised_loss, distill_loss

    best_ap50 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    patience = 8
    rng = np.random.default_rng(SEED)
    history = []

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(x_train))
        total_losses = []
        supervised_losses = []
        distill_losses = []

        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            total, supervised, distill = train_step(
                x_train[idx], y_train[idx], teacher_scores[idx]
            )
            total_losses.append(float(total.numpy()))
            supervised_losses.append(float(supervised.numpy()))
            distill_losses.append(float(distill.numpy()))

        metrics = detection_metrics(
            model, x_val, val_ids, ground_truth
        )
        ap50 = float(metrics["ap50"])

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(total_losses)),
            "supervised_loss": float(np.mean(supervised_losses)),
            "distillation_loss": float(np.mean(distill_losses)),
            "validation_ap50": ap50,
            "validation_precision_at_0_25": float(
                metrics["precision_at_0_25"]
            ),
            "validation_recall_at_0_25": float(
                metrics["recall_at_0_25"]
            ),
            "learning_rate": float(optimizer.learning_rate.numpy()),
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"loss={row['train_loss']:.4f} | "
            f"supervised={row['supervised_loss']:.4f} | "
            f"distill={row['distillation_loss']:.4f} | "
            f"AP50={ap50:.4f} | "
            f"P={row['validation_precision_at_0_25']:.4f} | "
            f"R={row['validation_recall_at_0_25']:.4f}"
        )

        if ap50 > best_ap50:
            best_ap50 = ap50
            best_epoch = epoch
            epochs_without_improvement = 0
            model.save_weights(str(BEST_WEIGHTS))
            (RUN / "best_metrics.json").write_text(
                json.dumps(metrics, indent=2)
            )
            print("  Saved best AP50 checkpoint.")
        else:
            epochs_without_improvement += 1

        (RUN / "history.json").write_text(
            json.dumps(history, indent=2)
        )

        # One simple LR reduction if the metric stalls; no parameter sweep.
        if epochs_without_improvement in (4,):
            optimizer.learning_rate.assign(
                optimizer.learning_rate * 0.5
            )
            print("  AP50 stalled: halving learning rate.")

        if epochs_without_improvement >= patience:
            print("Early stopping: validation AP50 has plateaued.")
            break

    if not BEST_WEIGHTS.is_file():
        raise RuntimeError("No valid checkpoint was saved.")

    model.load_weights(str(BEST_WEIGHTS))
    model.save(str(MODEL_PATH), include_optimizer=False)

    final_metrics = detection_metrics(
        model, x_val, val_ids, ground_truth
    )

    baseline_path = (
        ROOT / "runs/colibry_student_compile"
        / "float_vs_int8_validation.json"
    )
    baseline = None
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text())["float"]

    results = {
        "model_path": str(MODEL_PATH),
        "training_dataset": str(train_dataset),
        "training_images": len(train_records),
        "parameters": int(model.count_params()),
        "best_epoch_by_ap50": best_epoch,
        "best_ap50": best_ap50,
        "final_saved_model_metrics": final_metrics,
        "original_float_baseline": baseline,
        "distillation_weight": DISTILL_WEIGHT,
        "teacher_score_min": TEACHER_SCORE_MIN,
        "match_iou_min": MATCH_IOU_MIN,
        "note": (
            "Ground-truth boxes supervise localization. Teacher confidence "
            "scores supervise objectness for matched GT cells; background "
            "cells remain negative. AP50 was monitored each epoch on the "
            "existing validation set, so this is a model-selection metric, "
            "not a new untouched test estimate."
        ),
    }

    RESULT_PATH.write_text(json.dumps(results, indent=2))

    print("\n===== TEACHER SCORE DISTILLATION RESULTS =====")
    print(json.dumps(results, indent=2))
    print("\nSaved model:", MODEL_PATH)
    print("Saved results:", RESULT_PATH)


if __name__ == "__main__":
    main()
