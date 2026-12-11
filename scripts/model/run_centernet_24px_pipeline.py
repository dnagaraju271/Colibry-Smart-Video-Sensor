#!/usr/bin/env python3
"""Train and evaluate a compact center-heatmap person detector.

Expected location in the project: scripts/model/run_centernet_24px_pipeline.py
Dataset: dataset/coco_person_hardneg/processed/{images,labels}/{train,val}
Output: runs/fresh_coco_centernet_24px/

The model uses Conv2D, DepthwiseConv2D, ReLU and a single Conv2D output head.
The heatmap/box losses and post-processing are implemented in Python and are
not part of the inference model graph.
"""
from pathlib import Path
import json
import random
import sys

import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras import layers
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_hardneg/processed"
BASELINE_MODEL = ROOT / "runs/fresh_coco_24px_training/visible_person_detector.h5"
BASELINE_METRICS = ROOT / "runs/fresh_coco_24px_training/validation_metrics.json"
OUT_DIR = ROOT / "runs/fresh_coco_centernet_24px"
MODEL_PATH = OUT_DIR / "centernet_person_detector.h5"

IMAGE_H, IMAGE_W = 128, 160
ROWS, COLS = 32, 40
MIN_HEIGHT_PX = 24
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 5e-4
CONF_THRESHOLDS = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90]
IOU_THRESHOLD = 0.50
PRE_NMS_TOP_K = 300
MAX_DETECTIONS = 100
GAUSSIAN_RADIUS = 2
GAUSSIAN_SIGMA = 1.0


def read_labels(label_path):
    """Return filtered normalized XYXY boxes and YOLO XYWH rows."""
    gt_boxes = []
    labels = []
    content = label_path.read_text().strip()
    if not content:
        return gt_boxes, labels

    for line_no, line in enumerate(content.splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_no}: expected 5 values")
        cls, cx, cy, w, h = map(float, fields)
        if cls != 0:
            raise ValueError(f"{label_path}:{line_no}: expected class 0")
        if not np.isfinite([cx, cy, w, h]).all() or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{label_path}:{line_no}: invalid YOLO box")
        if h * IMAGE_H < MIN_HEIGHT_PX:
            continue
        x1 = max(0.0, cx - w / 2)
        y1 = max(0.0, cy - h / 2)
        x2 = min(1.0, cx + w / 2)
        y2 = min(1.0, cy + h / 2)
        if x2 <= x1 or y2 <= y1:
            continue
        gt_boxes.append([x1, y1, x2, y2])
        labels.append((cx, cy, w, h))
    return gt_boxes, labels


def make_center_target(label_path):
    """CenterNet-style Gaussian heatmap plus center-cell box regression."""
    heatmap = np.zeros((ROWS, COLS), dtype=np.float32)
    target = np.zeros((ROWS, COLS, 5), dtype=np.float32)
    _, labels = read_labels(label_path)

    # The output has one box regressor per cell. In rare cell collisions keep
    # the larger visible person, as done in the baseline target encoder.
    cell_boxes = {}
    for cx, cy, w, h in labels:
        col = min(int(cx * COLS), COLS - 1)
        row = min(int(cy * ROWS), ROWS - 1)
        area = w * h
        cell_boxes.setdefault((row, col), []).append((area, cx, cy, w, h))

    selected = []
    for (row, col), candidates in cell_boxes.items():
        candidates.sort(key=lambda b: (-b[0], b[2], b[1]))
        _, cx, cy, w, h = candidates[0]
        selected.append((row, col, cx, cy, w, h))

    # A Gaussian neighborhood teaches the score map to form a peak at each
    # center instead of marking only one hard positive cell.
    for row, col, cx, cy, w, h in selected:
        for dy in range(-GAUSSIAN_RADIUS, GAUSSIAN_RADIUS + 1):
            rr = row + dy
            if rr < 0 or rr >= ROWS:
                continue
            for dx in range(-GAUSSIAN_RADIUS, GAUSSIAN_RADIUS + 1):
                cc = col + dx
                if cc < 0 or cc >= COLS:
                    continue
                value = np.exp(-(dx * dx + dy * dy) / (2 * GAUSSIAN_SIGMA ** 2))
                heatmap[rr, cc] = max(heatmap[rr, cc], float(value))

        heatmap[row, col] = 1.0
        target[row, col, 1:5] = [
            cx * COLS - col,
            cy * ROWS - row,
            w,
            h,
        ]

    target[..., 0] = heatmap
    return target, len(labels), len(selected)


def load_split(split, with_targets):
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split
    image_paths = {p.stem: p for p in image_dir.glob("*.png")}
    label_paths = {p.stem: p for p in label_dir.glob("*.txt")}
    if not image_paths:
        raise FileNotFoundError(f"No images in {image_dir}")
    if set(image_paths) != set(label_paths):
        raise RuntimeError(f"Image/label IDs do not match for {split}")

    ids = sorted(image_paths)
    x_list, y_list, gt = [], [], {}
    original_boxes = 0
    retained_centers = 0
    for image_id in ids:
        with Image.open(image_paths[image_id]) as im:
            pixels = np.asarray(im.convert("L"), dtype=np.uint8)
        if pixels.shape != (IMAGE_H, IMAGE_W):
            raise ValueError(f"{image_id}: expected {(IMAGE_H, IMAGE_W)}, got {pixels.shape}")
        x_list.append(pixels[..., None].astype(np.float32) / 255.0)
        gt_boxes, _ = read_labels(label_paths[image_id])
        gt[image_id] = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        original_boxes += len(gt_boxes)
        if with_targets:
            target, count, centers = make_center_target(label_paths[image_id])
            y_list.append(target)
            retained_centers += centers

    x = np.stack(x_list).astype(np.float32)
    print(f"\n=== {split.upper()} DATA ===")
    print("Images:", len(ids))
    print("Image tensor:", x.shape)
    print("Eligible ground-truth boxes:", original_boxes)
    if with_targets:
        y = np.stack(y_list).astype(np.float32)
        print("Target tensor:", y.shape)
        print("Retained center locations:", retained_centers)
        print("Images with eligible people:", sum(len(v) > 0 for v in gt.values()))
        return ids, x, y, gt
    return ids, x, gt


def build_model():
    inputs = keras.Input(shape=(IMAGE_H, IMAGE_W, 1), name="grayscale_input")
    x = layers.Conv2D(16, 3, strides=2, padding="same", activation="relu", name="stem_conv")(inputs)
    x = layers.DepthwiseConv2D(3, strides=2, padding="same", activation="relu", name="stride4_depthwise")(x)
    x = layers.Conv2D(32, 1, padding="same", activation="relu", name="feature_projection")(x)
    for block in range(1, 5):
        x = layers.DepthwiseConv2D(3, padding="same", activation="relu", name=f"depthwise_{block}")(x)
        x = layers.Conv2D(32, 1, padding="same", activation="relu", name=f"pointwise_{block}")(x)
    outputs = layers.Conv2D(5, 1, padding="same", activation="linear", name="center_heatmap_and_box")(x)
    model = keras.Model(inputs, outputs, name="centernet_lite_person_detector")
    kernel, bias = model.layers[-1].get_weights()
    bias[0] = -2.19  # low initial center probability
    model.layers[-1].set_weights([kernel, bias])
    return model


def center_giou_loss(y_true, y_pred):
    heatmap_t = y_true[..., 0]
    logits = y_pred[..., 0]
    probabilities = tf.clip_by_value(tf.sigmoid(logits), 1e-6, 1.0 - 1e-6)
    center_mask = tf.cast(heatmap_t >= 0.999, tf.float32)
    negative_mask = tf.cast(heatmap_t < 0.999, tf.float32)

    positive_loss = tf.math.log(probabilities) * tf.square(1.0 - probabilities) * center_mask
    negative_loss = (
        tf.math.log(1.0 - probabilities)
        * tf.square(probabilities)
        * tf.pow(1.0 - heatmap_t, 4.0)
        * negative_mask
    )
    positives_per_image = tf.reduce_sum(center_mask, axis=[1, 2])
    heatmap_loss = -tf.reduce_sum(positive_loss + negative_loss, axis=[1, 2]) / tf.maximum(positives_per_image, 1.0)
    heatmap_loss = tf.reduce_mean(heatmap_loss)

    true_v = y_true[..., 1:5]
    pred_v = tf.sigmoid(y_pred[..., 1:5])
    error = tf.abs(pred_v - true_v)
    delta = 0.1
    huber = tf.where(error <= delta, 0.5 * tf.square(error), delta * (error - 0.5 * delta))
    coord_sum = tf.reduce_sum(huber * center_mask[..., None], axis=[1, 2, 3])
    coord_loss = tf.reduce_mean(coord_sum / tf.maximum(positives_per_image * 4.0, 1.0))

    rows = tf.cast(tf.range(ROWS)[None, :, None], tf.float32)
    cols = tf.cast(tf.range(COLS)[None, None, :], tf.float32)
    tx = (cols + true_v[..., 0]) / COLS
    ty = (rows + true_v[..., 1]) / ROWS
    tw, th = true_v[..., 2], true_v[..., 3]
    px = (cols + pred_v[..., 0]) / COLS
    py = (rows + pred_v[..., 1]) / ROWS
    pw, ph = pred_v[..., 2], pred_v[..., 3]

    tx1 = tf.clip_by_value(tx - tw / 2, 0.0, 1.0)
    ty1 = tf.clip_by_value(ty - th / 2, 0.0, 1.0)
    tx2 = tf.clip_by_value(tx + tw / 2, 0.0, 1.0)
    ty2 = tf.clip_by_value(ty + th / 2, 0.0, 1.0)
    px1 = tf.clip_by_value(px - pw / 2, 0.0, 1.0)
    py1 = tf.clip_by_value(py - ph / 2, 0.0, 1.0)
    px2 = tf.clip_by_value(px + pw / 2, 0.0, 1.0)
    py2 = tf.clip_by_value(py + ph / 2, 0.0, 1.0)
    inter_w = tf.maximum(tf.minimum(tx2, px2) - tf.maximum(tx1, px1), 0.0)
    inter_h = tf.maximum(tf.minimum(ty2, py2) - tf.maximum(ty1, py1), 0.0)
    inter = inter_w * inter_h
    area_t = (tx2 - tx1) * (ty2 - ty1)
    area_p = (px2 - px1) * (py2 - py1)
    union = area_t + area_p - inter
    iou = inter / (union + 1e-7)
    enc_x1 = tf.minimum(tx1, px1)
    enc_y1 = tf.minimum(ty1, py1)
    enc_x2 = tf.maximum(tx2, px2)
    enc_y2 = tf.maximum(ty2, py2)
    enc_area = (enc_x2 - enc_x1) * (enc_y2 - enc_y1)
    giou = iou - (enc_area - union) / (enc_area + 1e-7)
    giou_sum = tf.reduce_sum((1.0 - giou) * center_mask, axis=[1, 2])
    giou_loss = tf.reduce_mean(giou_sum / tf.maximum(positives_per_image, 1.0))

    return heatmap_loss + 2.0 * giou_loss + coord_loss


def sigmoid(x):
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def box_iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_a = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area_b = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def decode_center_output(output):
    scores_map = sigmoid(output[..., 0])
    padded = np.pad(scores_map, ((1, 1), (1, 1)), constant_values=-np.inf)
    neighbors = [padded[dy:dy + ROWS, dx:dx + COLS] for dy in range(3) for dx in range(3)]
    peaks = scores_map >= (np.maximum.reduce(neighbors) - 1e-7)
    cells = np.argwhere(peaks & (scores_map >= 0.005))
    if not len(cells):
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    boxes, scores = [], []
    pred_box = sigmoid(output[..., 1:5])
    for row, col in cells:
        offx, offy, w, h = pred_box[row, col]
        cx = (col + offx) / COLS
        cy = (row + offy) / ROWS
        box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)
        box = np.clip(box, 0.0, 1.0)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if (box[3] - box[1]) * IMAGE_H < MIN_HEIGHT_PX:
            continue
        boxes.append(box)
        scores.append(float(scores_map[row, col]))

    if not scores:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if len(scores) > PRE_NMS_TOP_K:
        idx = np.argpartition(scores, -PRE_NMS_TOP_K)[-PRE_NMS_TOP_K:]
        boxes, scores = boxes[idx], scores[idx]
    order = np.argsort(scores)[::-1]
    kept = []
    while len(order) and len(kept) < MAX_DETECTIONS:
        idx = int(order[0])
        kept.append(idx)
        if len(order) == 1:
            break
        rest = order[1:]
        ious = box_iou(boxes[idx], boxes[rest])
        order = rest[ious < IOU_THRESHOLD]
    return boxes[kept], scores[kept]


def evaluate_predictions(predictions, ground_truth, threshold):
    total_gt = sum(len(v) for v in ground_truth.values())
    ranked = [(float(score), image_id, box) for image_id, (boxes, scores) in predictions.items() for box, score in zip(boxes, scores)]
    ranked.sort(key=lambda x: x[0], reverse=True)
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in ground_truth.items()}
    tps, fps = [], []
    for score, image_id, box in ranked:
        gt = ground_truth[image_id]
        unmatched = np.flatnonzero(~matched[image_id])
        if not len(unmatched):
            tps.append(0); fps.append(1); continue
        ious = box_iou(box, gt)
        best = int(unmatched[np.argmax(ious[unmatched])])
        if ious[best] >= IOU_THRESHOLD:
            matched[image_id][best] = True
            tps.append(1); fps.append(0)
        else:
            tps.append(0); fps.append(1)

    if ranked and total_gt:
        tp_cum = np.cumsum(tps)
        fp_cum = np.cumsum(fps)
        recall_curve = tp_cum / total_gt
        precision_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1)
        ap = np.mean([
            np.max(precision_curve[recall_curve >= r]) if np.any(recall_curve >= r) else 0.0
            for r in np.linspace(0.0, 1.0, 101)
        ])
    else:
        ap = 0.0

    tp = fp = fn = 0
    for image_id, (boxes, scores) in predictions.items():
        gt = ground_truth[image_id]
        used = np.zeros(len(gt), dtype=bool)
        selected = np.flatnonzero(scores >= threshold)
        selected = selected[np.argsort(scores[selected])[::-1]]
        for idx in selected:
            unmatched = np.flatnonzero(~used)
            if not len(unmatched):
                fp += 1; continue
            ious = box_iou(boxes[idx], gt)
            best = int(unmatched[np.argmax(ious[unmatched])])
            if ious[best] >= IOU_THRESHOLD:
                used[best] = True; tp += 1
            else:
                fp += 1
        fn += int((~used).sum())
    return {
        "ap50_101_point_interpolation": float(ap),
        "confidence_threshold": float(threshold),
        "iou_threshold": IOU_THRESHOLD,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "ground_truth_boxes": total_gt,
        "validation_images": len(ground_truth),
    }


def draw_visualization(ids, images, ground_truth, predictions, stats, destination):
    positive = [i for i in ids if len(ground_truth[i]) > 0]
    negative = [i for i in ids if len(ground_truth[i]) == 0]
    records = []
    for image_id in positive:
        records.append((image_id, stats[image_id]["tp"], stats[image_id]["fp"], stats[image_id]["fn"], True))
    selected = []
    # Pick examples with matches, many false positives, and misses.
    for key in [lambda r: (-r[1], r[2]), lambda r: (-r[2], -r[3]), lambda r: (-r[3], -r[2])]:
        for item in sorted(records, key=key):
            if item not in selected:
                selected.append(item); break
    negative_ranked = sorted(
        [(i, 0, int(np.sum(predictions[i][1] >= 0.25)), 0, False) for i in negative],
        key=lambda r: -r[2]
    )
    for item in negative_ranked:
        if item not in selected:
            selected.append(item)
        if len(selected) >= 6:
            break
    for item in sorted(records, key=lambda r: -r[2]):
        if item not in selected:
            selected.append(item)
        if len(selected) >= 6:
            break
    selected = selected[:6]

    cell_w, image_h, header_h, footer_h = 480, 384, 30, 42
    cell_h = header_h + image_h + footer_h
    canvas = Image.new("RGB", (cell_w * 3, 35 + cell_h * 2), (30, 30, 30))
    d = ImageDraw.Draw(canvas)
    d.text((10, 10), "Center-heatmap detector | GT: green | Pred: red | score >= 0.25 | local peaks + NMS", fill="white")
    for index, (image_id, tp, fp, fn, is_pos) in enumerate(selected):
        col, row = index % 3, index // 3
        ox, oy = col * cell_w, 35 + row * cell_h
        gt = ground_truth[image_id]
        boxes, scores = predictions[image_id]
        d.text((ox + 8, oy + 8), f"ID {image_id} | GT {len(gt)} | TP {tp} FP {fp} FN {fn}", fill="white")
        img = Image.fromarray(np.clip(images[index if False else ids.index(image_id)][..., 0] * 255, 0, 255).astype(np.uint8)).convert("RGB")
        img = img.resize((cell_w, image_h), Image.Resampling.NEAREST)
        canvas.paste(img, (ox, oy + header_h))
        for box in gt:
            x1, y1, x2, y2 = box
            d.rectangle((ox+x1*cell_w, oy+header_h+y1*image_h, ox+x2*cell_w, oy+header_h+y2*image_h), outline=(0,255,0), width=3)
        keep = np.flatnonzero(scores >= 0.25)
        keep = keep[np.argsort(scores[keep])[::-1]][:10]
        for idx in keep:
            x1, y1, x2, y2 = boxes[idx]
            d.rectangle((ox+x1*cell_w, oy+header_h+y1*image_h, ox+x2*cell_w, oy+header_h+y2*image_h), outline=(255,40,40), width=3)
        d.text((ox+8, oy+header_h+image_h+8), f"Showing {len(keep)} highest-confidence predictions (max 10)", fill="white")
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def main():
    if OUT_DIR.exists():
        raise SystemExit(f"Output directory already exists: {OUT_DIR}\nNothing overwritten. Rename or archive it before a new run.")
    if not (DATASET / "images/train").exists():
        raise FileNotFoundError(f"Missing expanded dataset: {DATASET}")
    if not BASELINE_MODEL.exists():
        raise FileNotFoundError(f"Baseline model not found: {BASELINE_MODEL}")

    random.seed(20261013)
    np.random.seed(20261013)
    tf.random.set_seed(20261013)
    OUT_DIR.mkdir(parents=True, exist_ok=False)

    train_ids, x_train, y_train, train_gt = load_split("train", True)
    val_ids, x_val, y_val, val_gt = load_split("val", True)

    model = build_model()
    expected = (None, ROWS, COLS, 5)
    if model.output_shape != expected:
        raise RuntimeError(f"Expected model output {expected}, got {model.output_shape}")
    print("\n=== CENTER-HEATMAP MODEL ===")
    print("Input:", model.input_shape)
    print("Output:", model.output_shape)
    print("Parameters:", model.count_params())
    print("Minimum visible-person height:", MIN_HEIGHT_PX)
    model.summary()
    model.compile(optimizer=keras.optimizers.legacy.Adam(learning_rate=LEARNING_RATE), loss=center_giou_loss)

    best_weights = OUT_DIR / "best.weights.h5"
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(best_weights), monitor="val_loss", save_best_only=True, save_weights_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        keras.callbacks.CSVLogger(str(OUT_DIR / "history.csv")),
    ]
    print("\nStarting center-heatmap training...")
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True, callbacks=callbacks, verbose=1)
    if best_weights.exists():
        model.load_weights(str(best_weights))
    model.save(str(MODEL_PATH), include_optimizer=False)
    summary = {
        "training_images": len(train_ids),
        "validation_images": len(val_ids),
        "minimum_person_height_px": MIN_HEIGHT_PX,
        "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "best_validation_loss": float(np.min(history.history["val_loss"])),
        "parameters": int(model.count_params()),
        "model_path": str(MODEL_PATH),
        "note": "Center heatmap with Gaussian targets and center-only box regression; validation loss is not AP.",
    }
    (OUT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== CENTER-HEATMAP TRAINING COMPLETE ===")
    for key, value in summary.items():
        print(f"{key}: {value}")

    # Run the original model through the same center-peak decoder to make a
    # more comparable decoder-specific baseline, plus evaluate the new model.
    baseline = keras.models.load_model(str(BASELINE_MODEL), compile=False)
    base_outputs = baseline.predict(x_val, batch_size=BATCH_SIZE, verbose=1)
    new_outputs = model.predict(x_val, batch_size=BATCH_SIZE, verbose=1)
    base_predictions = {i: decode_center_output(o) for i, o in zip(val_ids, base_outputs)}
    new_predictions = {i: decode_center_output(o) for i, o in zip(val_ids, new_outputs)}

    baseline_same_decoder = evaluate_predictions(base_predictions, val_gt, 0.25)
    new_metrics = evaluate_predictions(new_predictions, val_gt, 0.25)
    sweep = [evaluate_predictions(new_predictions, val_gt, t) for t in CONF_THRESHOLDS]

    per_image_stats = {}
    for image_id, (boxes, scores) in new_predictions.items():
        gt = val_gt[image_id]
        used = np.zeros(len(gt), dtype=bool)
        tp = fp = 0
        selected = np.flatnonzero(scores >= 0.25)
        selected = selected[np.argsort(scores[selected])[::-1]]
        for idx in selected:
            unmatched = np.flatnonzero(~used)
            if not len(unmatched):
                fp += 1; continue
            ious = box_iou(boxes[idx], gt)
            best = int(unmatched[np.argmax(ious[unmatched])])
            if ious[best] >= IOU_THRESHOLD:
                used[best] = True; tp += 1
            else:
                fp += 1
        per_image_stats[image_id] = {"tp": tp, "fp": fp, "fn": int((~used).sum())}

    comparison = {
        "baseline_original_model_same_local_peak_decoder": baseline_same_decoder,
        "center_heatmap_model": new_metrics,
        "threshold_sweep": sweep,
        "old_baseline_regular_decoder_ap50_for_reference_only": None,
        "note": "Use same local-peak decoder metrics for comparison; decoder protocol differs from earlier regular-decoder AP50.",
    }
    if BASELINE_METRICS.exists():
        try:
            old_metrics = json.loads(BASELINE_METRICS.read_text())
            comparison["old_baseline_regular_decoder_ap50_for_reference_only"] = old_metrics.get("ap50_101_point_interpolation")
        except Exception:
            pass
    (OUT_DIR / "validation_metrics.json").write_text(json.dumps(comparison, indent=2))
    (OUT_DIR / "threshold_sweep.json").write_text(json.dumps(sweep, indent=2))

    print("\n=== VALIDATION METRICS — SAME LOCAL-PEAK DECODER ===")
    for label, metrics in [("Baseline original model", baseline_same_decoder), ("Center-heatmap model", new_metrics)]:
        print("\n" + label)
        for key, value in metrics.items():
            print(f"  {key}: {value}")
    print("\n=== CENTER-HEATMAP CONFIDENCE SWEEP ===")
    for row in sweep:
        print(f"threshold={row['confidence_threshold']:.2f} precision={row['precision']:.4f} recall={row['recall']:.4f} TP={row['true_positives']} FP={row['false_positives']} FN={row['false_negatives']}")

    # Objectness score separation diagnostic at ground-truth center cells.
    pos_scores, bg_scores = [], []
    for image_id, output in zip(val_ids, new_outputs):
        score_map = sigmoid(output[..., 0])
        positive_cells = set()
        for box in val_gt[image_id]:
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            c = min(int(cx * COLS), COLS - 1)
            r = min(int(cy * ROWS), ROWS - 1)
            positive_cells.add((r, c))
        mask = np.zeros((ROWS, COLS), dtype=bool)
        for r, c in positive_cells:
            mask[r, c] = True
        pos_scores.extend(score_map[mask].tolist())
        bg_scores.extend(score_map[~mask].tolist())

    def quantile_summary(values):
        q = np.quantile(np.asarray(values), [0, .25, .5, .75, .9, .99, 1])
        return dict(zip(["min", "p25", "median", "p75", "p90", "p99", "max"], map(float, q)))
    diagnostic = {"positive_center_score_quantiles": quantile_summary(pos_scores), "background_score_quantiles": quantile_summary(bg_scores)}
    (OUT_DIR / "score_diagnostics.json").write_text(json.dumps(diagnostic, indent=2))
    print("\n=== OBJECTNESS SCORE DIAGNOSTICS ===")
    print(json.dumps(diagnostic, indent=2))

    draw_visualization(val_ids, x_val, val_gt, new_predictions, per_image_stats, OUT_DIR / "visualizations/centernet_examples.png")
    print("\nSaved all outputs under:", OUT_DIR)
    print("Metrics:", OUT_DIR / "validation_metrics.json")
    print("Threshold sweep:", OUT_DIR / "threshold_sweep.json")
    print("Visualization:", OUT_DIR / "visualizations/centernet_examples.png")
    print("This is still a software evaluation. NPU compilation and board inference must be checked separately.")


if __name__ == "__main__":
    main()
