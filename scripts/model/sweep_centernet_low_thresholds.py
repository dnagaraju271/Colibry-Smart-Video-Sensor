from pathlib import Path
import sys
import json

import numpy as np
import tf_keras as keras

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/model"))

import run_centernet_24px_pipeline as c

MODEL_PATH = ROOT / "runs/fresh_coco_centernet_24px/centernet_person_detector.h5"
OUT_PATH = ROOT / "runs/fresh_coco_centernet_24px/low_threshold_sweep.json"

THRESHOLDS = [
    0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07,
    0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15
]


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    if OUT_PATH.exists():
        raise FileExistsError(
            f"{OUT_PATH} already exists; rename it before rerunning."
        )

    ids, x_val, gt = c.load_split("val", False)
    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    outputs = model.predict(x_val, batch_size=8, verbose=1)

    predictions = {
        image_id: c.decode_center_output(output)
        for image_id, output in zip(ids, outputs)
    }

    total_candidates = sum(len(scores) for _, scores in predictions.values())
    print("\nDecoded boxes before the confidence threshold:", total_candidates)

    results = []
    print("\n=== CENTER-HEATMAP LOW-THRESHOLD SWEEP ===")
    print("threshold | precision | recall | TP | FP | FN | AP50")

    for threshold in THRESHOLDS:
        metrics = c.evaluate_predictions(predictions, gt, threshold)
        results.append(metrics)
        print(
            f"{threshold:9.2f} | "
            f"{metrics['precision']:.4f} | "
            f"{metrics['recall']:.4f} | "
            f"{metrics['true_positives']:3d} | "
            f"{metrics['false_positives']:5d} | "
            f"{metrics['false_negatives']:3d} | "
            f"{metrics['ap50_101_point_interpolation']:.5f}"
        )

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print("\nSaved:", OUT_PATH)


if __name__ == "__main__":
    main()
