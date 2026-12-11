import numpy as np
import tf_keras as keras

from grid_target_utils import encode_yolo_label, SLOTS_PER_CELL as TARGET_SLOTS
from evaluate_diverse_160_giou import (
    ROOT, DATASET, MODEL_PATH,
    ROWS, COLS, SLOTS, VALUES,
    IOU_THRESHOLD, load_validation_data,
    decode_and_nms, box_iou, sigmoid,
)


def describe(name, values):
    print(f"\n{name}: {len(values)} values")
    if not len(values):
        print("No values available.")
        return

    print("Mean:", float(values.mean()))
    print("Median:", float(np.median(values)))
    print("Percentiles [90, 95, 99, 100]:",
          np.percentile(values, [90, 95, 99, 100]).tolist())


def match_at_threshold(predictions, ground_truth, threshold):
    tp = fp = fn = 0

    for image_id, (boxes, scores) in predictions.items():
        gt = ground_truth[image_id]
        selected = np.flatnonzero(scores >= threshold)
        selected = selected[np.argsort(scores[selected])[::-1]]
        matched = np.zeros(len(gt), dtype=bool)

        for idx in selected:
            if len(gt) == 0:
                fp += 1
                continue

            ious = box_iou(boxes[idx], gt)
            unmatched = np.flatnonzero(~matched)

            if len(unmatched):
                best = int(unmatched[np.argmax(ious[unmatched])])
            else:
                best = -1

            if best >= 0 and ious[best] >= IOU_THRESHOLD:
                matched[best] = True
                tp += 1
            else:
                fp += 1

        fn += int((~matched).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return tp, fp, fn, precision, recall


def main():
    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    images, ground_truth = load_validation_data()
    image_ids = sorted(images)

    x = np.stack([images[k] for k in image_ids])
    raw_predictions = model.predict(x, batch_size=8, verbose=0)

    positive_scores = []
    background_scores = []
    predictions = {}

    label_dir = DATASET / "labels/val"

    for image_id, raw in zip(image_ids, raw_predictions):
        # Inspect confidence at labelled target cells vs background cells.
        target, _ = encode_yolo_label(label_dir / f"{image_id}.txt")

        # The target encoder creates four slots. The trained model
        # predicts one slot, so evaluate the same slot-0 targets.
        target = target.reshape(
            ROWS, COLS, TARGET_SLOTS, VALUES
        )[..., 0, :]
        positive = target[..., 0] == 1

        pred_grid = raw.reshape(ROWS, COLS, VALUES)
        scores_grid = sigmoid(pred_grid[..., 0])

        positive_scores.extend(scores_grid[positive].tolist())
        background_scores.extend(scores_grid[~positive].tolist())

        boxes, scores = decode_and_nms(raw)
        predictions[image_id] = (boxes, scores)

    print("\n=== DIVERSE 160 MODEL: VALIDATION DIAGNOSTIC ===")
    print("Validation images:", len(image_ids))
    print("Ground-truth boxes:", sum(len(v) for v in ground_truth.values()))

    describe("Assigned person-cell confidence", np.asarray(positive_scores))
    describe("Background-cell confidence", np.asarray(background_scores))

    print("\n=== THRESHOLD SWEEP ===")
    print("Threshold | Detections | TP | FP | FN | Precision | Recall")

    for threshold in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        total_detections = sum(
            int(np.sum(scores >= threshold))
            for boxes, scores in predictions.values()
        )

        tp, fp, fn, precision, recall = match_at_threshold(
            predictions, ground_truth, threshold
        )

        print(
            f"{threshold:9.2f} | {total_detections:10d} | "
            f"{tp:3d} | {fp:5d} | {fn:3d} | "
            f"{precision:.5f} | {recall:.5f}"
        )

    print("\nDiagnostic complete. No models or image files were changed.")


if __name__ == "__main__":
    main()
