from pathlib import Path
import sys
import json

import numpy as np
import tf_keras as keras

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/model"))

import evaluate_fresh_coco_24px as ev

MODEL_PATH = ROOT / "runs/fresh_coco_24px_training/visible_person_detector.h5"
OUT_DIR = ROOT / "runs/local_peak_decoder_test"
THRESHOLDS = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]


def decode_with_local_peaks(output):
    # Suppress cells that are not the maximum in their 3x3 neighborhood.
    p = output.reshape(ev.ROWS, ev.COLS, ev.SLOTS, ev.VALUES).copy()
    score_map = ev.sigmoid(p[..., 0])[..., 0]

    padded = np.pad(
        score_map, ((1, 1), (1, 1)),
        mode="constant", constant_values=-np.inf
    )
    neighbors = [
        padded[dy:dy + ev.ROWS, dx:dx + ev.COLS]
        for dy in range(3)
        for dx in range(3)
    ]
    local_max = np.maximum.reduce(neighbors)
    peaks = score_map >= local_max - 1e-7

    # Suppressed cells become too low-confidence to be decoded as candidates.
    p[:, :, 0, 0] = np.where(peaks, p[:, :, 0, 0], -100.0)
    return ev.decode_and_nms(p)


def calculate_metrics(predictions, ground_truth, confidence):
    all_gt = sum(len(boxes) for boxes in ground_truth.values())
    ranked = []

    for image_id, (boxes, scores) in predictions.items():
        for box, score in zip(boxes, scores):
            ranked.append((float(score), image_id, box))

    ranked.sort(key=lambda item: item[0], reverse=True)

    matched = {
        image_id: np.zeros(len(boxes), dtype=bool)
        for image_id, boxes in ground_truth.items()
    }
    tp_ranked, fp_ranked = [], []

    for score, image_id, box in ranked:
        gt = ground_truth[image_id]
        unmatched = np.flatnonzero(~matched[image_id])

        if len(unmatched) == 0:
            tp_ranked.append(0)
            fp_ranked.append(1)
            continue

        ious = ev.box_iou(box, gt)
        best = int(unmatched[np.argmax(ious[unmatched])])

        if ious[best] >= ev.IOU_THRESHOLD:
            matched[image_id][best] = True
            tp_ranked.append(1)
            fp_ranked.append(0)
        else:
            tp_ranked.append(0)
            fp_ranked.append(1)

    if ranked and all_gt:
        tp_cum = np.cumsum(tp_ranked)
        fp_cum = np.cumsum(fp_ranked)
        recall_curve = tp_cum / all_gt
        precision_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1)
        ap_points = [
            float(np.max(precision_curve[recall_curve >= r]))
            if np.any(recall_curve >= r) else 0.0
            for r in np.linspace(0.0, 1.0, 101)
        ]
        ap50 = float(np.mean(ap_points))
    else:
        ap50 = 0.0

    tp = fp = fn = 0
    for image_id, (boxes, scores) in predictions.items():
        gt = ground_truth[image_id]
        matched_gt = np.zeros(len(gt), dtype=bool)
        selected = np.flatnonzero(scores >= confidence)
        selected = selected[np.argsort(scores[selected])[::-1]]

        for idx in selected:
            unmatched = np.flatnonzero(~matched_gt)
            if len(unmatched) == 0:
                fp += 1
                continue

            ious = ev.box_iou(boxes[idx], gt)
            best = int(unmatched[np.argmax(ious[unmatched])])
            if ious[best] >= ev.IOU_THRESHOLD:
                matched_gt[best] = True
                tp += 1
            else:
                fp += 1

        fn += int((~matched_gt).sum())

    return {
        "ap50_101_point_interpolation": ap50,
        "confidence_threshold": confidence,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "ground_truth_boxes": all_gt,
    }


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    images, ground_truth = ev.load_validation_data()
    ids = sorted(images)
    x = np.stack([images[k] for k in ids])

    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    raw_outputs = model.predict(x, batch_size=8, verbose=1)

    original = {}
    local_peaks = {}

    for image_id, raw in zip(ids, raw_outputs):
        original[image_id] = ev.decode_and_nms(raw)
        local_peaks[image_id] = decode_with_local_peaks(raw)

    print("\n=== DECODER COMPARISON ===")
    results = {}

    for name, predictions in [
        ("original_decoder", original),
        ("local_peak_decoder", local_peaks),
    ]:
        metrics = calculate_metrics(predictions, ground_truth, 0.25)
        results[name] = metrics
        print(f"\n{name}:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")

    print("\n=== LOCAL-PEAK CONFIDENCE SWEEP ===")
    sweep = []
    for threshold in THRESHOLDS:
        row = calculate_metrics(local_peaks, ground_truth, threshold)
        sweep.append(row)
        print(
            f"threshold={threshold:.2f} "
            f"precision={row['precision']:.4f} "
            f"recall={row['recall']:.4f} "
            f"TP={row['true_positives']} "
            f"FP={row['false_positives']} "
            f"FN={row['false_negatives']}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "decoder_comparison.json").write_text(
        json.dumps(results, indent=2)
    )
    (OUT_DIR / "local_peak_threshold_sweep.json").write_text(
        json.dumps(sweep, indent=2)
    )
    print("\nSaved results to:", OUT_DIR)


if __name__ == "__main__":
    main()
