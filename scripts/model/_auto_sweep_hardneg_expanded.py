from pathlib import Path
import json

import numpy as np
import tensorflow as tf
import tf_keras as keras
from PIL import Image

from grid_target_utils import encode_yolo_label

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_hardneg/processed"
MODEL_PATH = (
    ROOT / "runs/fresh_coco_hardneg_expanded_training"
    / "visible_person_detector.h5"
)
OUT_DIR = ROOT / "runs/fresh_coco_hardneg_expanded_training/confidence_sweep"

ROWS, COLS, SLOTS, VALUES = 32, 40, 1, 5
IOU_THRESHOLD = 0.50
CONF_THRESHOLD = 0.25
MIN_PERSON_HEIGHT_PX = 24
PRE_NMS_TOP_K = 300
MAX_DETECTIONS = 100


def sigmoid(x):
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def load_validation_data():
    images_dir = DATASET / "images/val"
    labels_dir = DATASET / "labels/val"

    images = {}
    ground_truth = {}

    for label_path in sorted(labels_dir.glob("*.txt")):
        image_id = label_path.stem
        image_path = images_dir / f"{image_id}.png"

        if not image_path.exists():
            raise FileNotFoundError(f"Missing image: {image_path}")

        with Image.open(image_path) as im:
            image = np.asarray(im.convert("L"), dtype=np.uint8)

        if image.shape != (128, 160):
            raise ValueError(f"Unexpected image shape: {image_path}")

        images[image_id] = image[..., None].astype(np.float32) / 255.0

        boxes = []
        content = label_path.read_text().strip()

        if content:
            for line in content.splitlines():
                cls, cx, cy, w, h = map(float, line.split())
                if cls != 0:
                    raise ValueError(f"Unexpected class in {label_path}")

                # Labels use normalized height; convert to 128-pixel units.
                if h * 128 < MIN_PERSON_HEIGHT_PX:
                    continue

                boxes.append([
                    max(0.0, cx - w / 2),
                    max(0.0, cy - h / 2),
                    min(1.0, cx + w / 2),
                    min(1.0, cy + h / 2),
                ])

        ground_truth[image_id] = np.asarray(
            boxes, dtype=np.float32
        ).reshape(-1, 4)

    return images, ground_truth


def box_iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    area_a = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area_b = (
        np.maximum(0, boxes[:, 2] - boxes[:, 0])
        * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    )

    return intersection / np.maximum(area_a + area_b - intersection, 1e-9)


def decode_and_nms(output):
    # Output contains raw logits and raw box predictions.
    p = output.reshape(ROWS, COLS, SLOTS, VALUES)

    scores = sigmoid(p[..., 0]).reshape(-1)
    box_values = sigmoid(p[..., 1:5])

    row_grid, col_grid = np.meshgrid(
        np.arange(ROWS), np.arange(COLS), indexing="ij"
    )
    row_grid = np.repeat(row_grid[..., None], SLOTS, axis=2)
    col_grid = np.repeat(col_grid[..., None], SLOTS, axis=2)

    cx = (col_grid + box_values[..., 0]) / COLS
    cy = (row_grid + box_values[..., 1]) / ROWS
    w = box_values[..., 2]
    h = box_values[..., 3]

    boxes = np.stack([
        cx - w / 2,
        cy - h / 2,
        cx + w / 2,
        cy + h / 2,
    ], axis=-1).reshape(-1, 4)

    boxes = np.clip(boxes, 0.0, 1.0)

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & ((boxes[:, 3] - boxes[:, 1]) * 128 >= MIN_PERSON_HEIGHT_PX)
        & (scores >= 0.005)
    )
    boxes, scores = boxes[valid], scores[valid]

    if len(scores) == 0:
        return np.empty((0, 4)), np.empty((0,))

    # Bound CPU cost before NMS.
    if len(scores) > PRE_NMS_TOP_K:
        top = np.argpartition(scores, -PRE_NMS_TOP_K)[-PRE_NMS_TOP_K:]
        boxes, scores = boxes[top], scores[top]

    order = np.argsort(scores)[::-1]
    kept = []

    while len(order) and len(kept) < MAX_DETECTIONS:
        idx = order[0]
        kept.append(idx)

        if len(order) == 1:
            break

        remaining = order[1:]
        ious = box_iou(boxes[idx], boxes[remaining])
        order = remaining[ious < 0.50]

    return boxes[kept], scores[kept]


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    print("Model input:", model.input_shape)
    print("Model output:", model.output_shape)

    images, ground_truth = load_validation_data()
    image_ids = sorted(images)

    x = np.stack([images[k] for k in image_ids])
    raw_predictions = model.predict(x, batch_size=8, verbose=1)

    predictions = {}
    for image_id, raw in zip(image_ids, raw_predictions):
        boxes, scores = decode_and_nms(raw)
        predictions[image_id] = (boxes, scores)

    all_gt = sum(len(v) for v in ground_truth.values())
    ranked = []

    for image_id, (boxes, scores) in predictions.items():
        for box, score in zip(boxes, scores):
            ranked.append((float(score), image_id, box))

    ranked.sort(key=lambda p: p[0], reverse=True)

    # AP50: globally rank detections and match each GT at most once.
    matched = {k: np.zeros(len(v), dtype=bool)
               for k, v in ground_truth.items()}
    tp, fp = [], []

    for score, image_id, box in ranked:
        gt = ground_truth[image_id]
        if len(gt) == 0:
            tp.append(0)
            fp.append(1)
            continue

        ious = box_iou(box, gt)
        unmatched = np.flatnonzero(~matched[image_id])

        if len(unmatched):
            best = int(unmatched[np.argmax(ious[unmatched])])
        else:
            best = -1

        if best >= 0 and ious[best] >= IOU_THRESHOLD:
            matched[image_id][best] = True
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)

    if ranked and all_gt:
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall = tp_cum / all_gt
        precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)

        # 101-point interpolated AP for this single IoU threshold.
        ap_points = []
        for r in np.linspace(0.0, 1.0, 101):
            eligible = precision[recall >= r]
            ap_points.append(float(np.max(eligible)) if len(eligible) else 0.0)
        ap50 = float(np.mean(ap_points))
    else:
        ap50 = 0.0

    # Precision/recall at confidence >= 0.25, IoU >= 0.50.
    tp_count = fp_count = 0
    fn_count = 0

    for image_id, (boxes, scores) in predictions.items():
        gt = ground_truth[image_id]
        matched_gt = np.zeros(len(gt), dtype=bool)

        selected = np.where(scores >= CONF_THRESHOLD)[0]
        selected = selected[np.argsort(scores[selected])[::-1]]

        for idx in selected:
            if len(gt) == 0:
                fp_count += 1
                continue

            ious = box_iou(boxes[idx], gt)
            unmatched = np.flatnonzero(~matched_gt)

            if len(unmatched):
                best = int(unmatched[np.argmax(ious[unmatched])])
            else:
                best = -1

            if best >= 0 and ious[best] >= IOU_THRESHOLD:
                matched_gt[best] = True
                tp_count += 1
            else:
                fp_count += 1

        fn_count += int((~matched_gt).sum())

    precision25 = tp_count / max(tp_count + fp_count, 1)
    recall25 = tp_count / max(tp_count + fn_count, 1)

    # Evaluate different operating thresholds on the same held-out set.
    threshold_rows = []
    thresholds = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90]

    for threshold in thresholds:
        tp_t = fp_t = fn_t = 0

        for image_id, (boxes, scores) in predictions.items():
            gt = ground_truth[image_id]
            matched_gt = np.zeros(len(gt), dtype=bool)

            selected = np.where(scores >= threshold)[0]
            selected = selected[np.argsort(scores[selected])[::-1]]

            for idx in selected:
                if len(gt) == 0:
                    fp_t += 1
                    continue

                ious = box_iou(boxes[idx], gt)
                unmatched = np.flatnonzero(~matched_gt)
                best = (
                    int(unmatched[np.argmax(ious[unmatched])])
                    if len(unmatched) else -1
                )

                if best >= 0 and ious[best] >= IOU_THRESHOLD:
                    matched_gt[best] = True
                    tp_t += 1
                else:
                    fp_t += 1

            fn_t += int((~matched_gt).sum())

        precision_t = tp_t / max(tp_t + fp_t, 1)
        recall_t = tp_t / max(tp_t + fn_t, 1)

        threshold_rows.append({
            "confidence_threshold": threshold,
            "true_positives": tp_t,
            "false_positives": fp_t,
            "false_negatives": fn_t,
            "precision": precision_t,
            "recall": recall_t,
        })

    print("\\n=== CONFIDENCE THRESHOLD SWEEP ===")
    print("threshold | TP | FP | FN | precision | recall")
    for row in threshold_rows:
        print(
            f"{row['confidence_threshold']:>9.2f} | "
            f"{row['true_positives']:>4} | "
            f"{row['false_positives']:>5} | "
            f"{row['false_negatives']:>4} | "
            f"{row['precision']:.4f} | {row['recall']:.4f}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sweep_path = OUT_DIR / "threshold_sweep.json"
    sweep_path.write_text(json.dumps(threshold_rows, indent=2))
    print("Saved threshold sweep:", sweep_path)

    results = {
        "validation_images": len(image_ids),
        "ground_truth_boxes": all_gt,
        "ap50_101_point_interpolation": ap50,
        "confidence_threshold": CONF_THRESHOLD,
        "iou_threshold": IOU_THRESHOLD,
        "precision_at_confidence_threshold": precision25,
        "recall_at_confidence_threshold": recall25,
        "true_positives_at_threshold": tp_count,
        "false_positives_at_threshold": fp_count,
        "false_negatives_at_threshold": fn_count,
        "note": (
            "Preliminary single-class evaluation with class-agnostic NMS, "
            "top-300 pre-NMS candidates, and up to 100 detections per image. "
            "Not an official COCO mAP evaluation."
        ),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUT_DIR / "validation_metrics.json"
    result_path.write_text(json.dumps(results, indent=2))

    print("\n=== VALIDATION DETECTION METRICS ===")
    for key, value in results.items():
        print(f"{key}: {value}")
    print("\nSaved:", result_path)


if __name__ == "__main__":
    main()
