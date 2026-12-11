from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import json
import sys

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_pretrained_teacher as teacher
import evaluate_fresh_coco_24px as ev
import compare_float_int8_validation as compare

MODEL_PATH = ROOT / "models/pretrained/efficientdet_lite0.tflite"
OUT_PATH = ROOT / "runs/teacher_guided_student_24px_v2/teacher_on_fresh_val_metrics.json"

MIN_HEIGHT = 24
MIN_SCORE = 0.005
NMS_IOU = 0.50
PRE_NMS_TOP_K = 300
MAX_DETECTIONS = 100


def limit_and_nms(boxes, scores):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)

    if len(boxes) == 0:
        return boxes, scores

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & ((boxes[:, 3] - boxes[:, 1]) * 128 >= MIN_HEIGHT)
        & (scores >= MIN_SCORE)
    )
    boxes, scores = boxes[valid], scores[valid]

    if not len(scores):
        return np.empty((0, 4), np.float32), np.empty((0,), np.float32)

    if len(scores) > PRE_NMS_TOP_K:
        top = np.argpartition(scores, -PRE_NMS_TOP_K)[-PRE_NMS_TOP_K:]
        boxes, scores = boxes[top], scores[top]

    order = np.argsort(scores)[::-1]
    kept = []

    while len(order) and len(kept) < MAX_DETECTIONS:
        idx = order[0]
        kept.append(idx)
        remaining = order[1:]
        if not len(remaining):
            break
        overlaps = ev.box_iou(boxes[idx], boxes[remaining])
        order = remaining[overlaps < NMS_IOU]

    return boxes[kept], scores[kept]


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Teacher model not found: {MODEL_PATH}")

    print("Loading existing validation images...")
    images, ground_truth = ev.load_validation_data()
    image_ids = sorted(images)

    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()

    predictions = {}
    for i, image_id in enumerate(image_ids, 1):
        gray = np.clip(
            np.rint(images[image_id][..., 0] * 255.0), 0, 255
        ).astype(np.uint8)

        # Suppress per-image diagnostic prints from the teacher helper.
        with redirect_stdout(StringIO()):
            boxes, scores, _ = teacher.get_teacher_outputs(
                interpreter, gray
            )

        predictions[image_id] = limit_and_nms(boxes, scores)

        if i % 50 == 0 or i == len(image_ids):
            print(f"Evaluated {i}/{len(image_ids)} images")

    metrics = compare.calculate_metrics(
        predictions, ground_truth, image_ids
    )

    result = {
        "model": str(MODEL_PATH),
        "validation_split": "dataset/coco_person_fresh/processed/images/val",
        "metrics": metrics,
        "note": (
            "Teacher evaluated on the same validation set and with the "
            "same box height rule, confidence floor, NMS and AP50 metric "
            "used for the custom detector."
        ),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2))

    print("\n===== TEACHER ON THE SAME VALIDATION SET =====")
    print(json.dumps(result, indent=2))
    print("\nSaved:", OUT_PATH)


if __name__ == "__main__":
    main()
