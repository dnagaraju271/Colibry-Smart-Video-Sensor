from pathlib import Path
import sys
import json

import numpy as np
import tf_keras as keras

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/model"))

import _auto_eval_hardneg_expanded as evaluator

MODEL_PATH = (
    ROOT / "runs/fresh_coco_hardneg_expanded_training"
    / "visible_person_detector.h5"
)
OUT_PATH = (
    ROOT / "runs/fresh_coco_hardneg_expanded_training"
    / "score_diagnostics.json"
)

ROWS, COLS = 32, 40
THRESHOLDS = [0.25, 0.50, 0.75, 0.85, 0.90, 0.95]


def quantiles(values):
    if not len(values):
        return {}
    q = np.quantile(values, [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1])
    return {
        name: float(value)
        for name, value in zip(
            ["min", "p25", "median", "p75", "p90", "p99", "max"], q
        )
    }


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    images, ground_truth = evaluator.load_validation_data()
    image_ids = sorted(images)

    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    x = np.stack([images[k] for k in image_ids])
    outputs = model.predict(x, batch_size=8, verbose=1)

    positive_scores = []
    background_scores = []
    person_boxes = 0
    collision_boxes = 0
    active_cells = 0

    for image_id, raw in zip(image_ids, outputs):
        scores = evaluator.sigmoid(raw[..., 0])
        gt = ground_truth[image_id]
        positive_cells = set()

        for box in gt:
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            col = min(int(cx * COLS), COLS - 1)
            row = min(int(cy * ROWS), ROWS - 1)

            person_boxes += 1
            positive_cells.add((row, col))

        collision_boxes += len(gt) - len(positive_cells)
        active_cells += len(positive_cells)

        positive_mask = np.zeros((ROWS, COLS), dtype=bool)
        for row, col in positive_cells:
            positive_mask[row, col] = True

        positive_scores.extend(scores[positive_mask].tolist())
        background_scores.extend(scores[~positive_mask].tolist())

    positive_scores = np.asarray(positive_scores)
    background_scores = np.asarray(background_scores)

    print("\n=== OBJECTNESS SCORE DIAGNOSTICS ===")
    print("Validation images:", len(image_ids))
    print("Eligible ground-truth boxes:", person_boxes)
    print("Unique positive center cells:", active_cells)
    print("Boxes sharing a center cell:", collision_boxes)
    print("Positive-cell score quantiles:", quantiles(positive_scores))
    print("Background-cell score quantiles:", quantiles(background_scores))

    rows = []
    print("\nthreshold | person cells above | background cells above")
    for threshold in THRESHOLDS:
        pos_count = int(np.sum(positive_scores >= threshold))
        bg_count = int(np.sum(background_scores >= threshold))
        row = {
            "threshold": threshold,
            "person_cells_above": pos_count,
            "person_cells_total": len(positive_scores),
            "background_cells_above": bg_count,
            "background_cells_total": len(background_scores),
            "person_cell_fraction": (
                pos_count / max(len(positive_scores), 1)
            ),
            "background_cell_fraction": (
                bg_count / max(len(background_scores), 1)
            ),
        }
        rows.append(row)
        print(
            f"{threshold:9.2f} | "
            f"{pos_count:6d}/{len(positive_scores):<6d} "
            f"({row['person_cell_fraction']:.3f}) | "
            f"{bg_count:8d}/{len(background_scores):<8d} "
            f"({row['background_cell_fraction']:.3f})"
        )

    OUT_PATH.write_text(json.dumps({
        "positive_score_quantiles": quantiles(positive_scores),
        "background_score_quantiles": quantiles(background_scores),
        "thresholds": rows,
        "note": (
            "Cell-level objectness diagnostic; not a detection metric. "
            "Cells containing eligible ground-truth centers are positive."
        ),
    }, indent=2))

    print("\nSaved:", OUT_PATH)


if __name__ == "__main__":
    main()
