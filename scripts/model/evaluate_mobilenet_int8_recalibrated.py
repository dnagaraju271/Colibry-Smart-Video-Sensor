from pathlib import Path
import json
import sys

import numpy as np
import tensorflow as tf
import tf_keras as keras

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/model"))

import evaluate_fresh_coco_24px as evaluator
import compare_float_int8_validation as metric_helper

FLOAT_MODEL = (
    ROOT / "runs/mobilenet_npu_deeper_training_v2"
    / "mobilenet_v1_person_detector.h5"
)
INT8_MODEL = (
    ROOT / "runs/mobilenet_npu_deeper_training_v2/quantized_recalibrated"
    / "mobilenet_v1_person_detector_int8_calibrated.tflite"
)
OUT_PATH = (
    ROOT / "runs/mobilenet_npu_deeper_training_v2/quantized_recalibrated"
    / "float_vs_int8_validation.json"
)

ROWS, COLS, VALUES = 8, 10, 5
MIN_HEIGHT_PX = 24
CONF_FLOOR = 0.005
IOU_NMS = 0.50
TOP_K = 300
MAX_DETECTIONS = 100


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def decode(raw):
    p = raw.reshape(ROWS, COLS, VALUES)
    scores = sigmoid(p[..., 0]).reshape(-1)
    b = sigmoid(p[..., 1:5])

    rr, cc = np.meshgrid(
        np.arange(ROWS), np.arange(COLS), indexing="ij"
    )
    cx = (cc + b[..., 0]) / COLS
    cy = (rr + b[..., 1]) / ROWS
    w, h = b[..., 2], b[..., 3]

    boxes = np.stack(
        [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
        axis=-1,
    ).reshape(-1, 4)
    boxes = np.clip(boxes, 0.0, 1.0)

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & ((boxes[:, 3] - boxes[:, 1]) * 128 >= MIN_HEIGHT_PX)
        & (scores >= CONF_FLOOR)
    )
    boxes, scores = boxes[valid], scores[valid]

    if not len(scores):
        return np.empty((0, 4)), np.empty((0,))

    if len(scores) > TOP_K:
        top = np.argpartition(scores, -TOP_K)[-TOP_K:]
        boxes, scores = boxes[top], scores[top]

    order = np.argsort(scores)[::-1]
    kept = []

    while len(order) and len(kept) < MAX_DETECTIONS:
        idx = order[0]
        kept.append(idx)
        rest = order[1:]
        if not len(rest):
            break
        overlaps = evaluator.box_iou(boxes[idx], boxes[rest])
        order = rest[overlaps < IOU_NMS]

    return boxes[kept], scores[kept]


def get_metrics(raw_outputs, ids, ground_truth):
    predictions = {
        image_id: decode(raw)
        for image_id, raw in zip(ids, raw_outputs)
    }
    return metric_helper.calculate_metrics(
        predictions, ground_truth, ids
    )


def main():
    for path in (FLOAT_MODEL, INT8_MODEL):
        if not path.is_file():
            raise FileNotFoundError(f"Missing model: {path}")

    print("Loading validation images...")
    images, ground_truth = evaluator.load_validation_data()
    ids = sorted(images)
    x = np.stack([images[k] for k in ids]).astype(np.float32)

    print("Validation images:", len(ids))
    print("Ground-truth boxes:", sum(len(ground_truth[k]) for k in ids))

    print("\nRunning float model...")
    model = keras.models.load_model(str(FLOAT_MODEL), compile=False)
    float_raw = model.predict(x, batch_size=8, verbose=1)
    float_metrics = get_metrics(float_raw, ids, ground_truth)
    del model, float_raw

    print("\nRunning INT8 TFLite model...")
    interpreter = tf.lite.Interpreter(model_path=str(INT8_MODEL))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    in_scale, in_zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]

    print("Input shape/dtype:", inp["shape"], inp["dtype"])
    print("Input quantization:", inp["quantization"])
    print("Output shape/dtype:", out["shape"], out["dtype"])
    print("Output quantization:", out["quantization"])

    if np.issubdtype(inp["dtype"], np.integer) and in_scale <= 0:
        raise ValueError("Invalid input quantization scale.")
    if np.issubdtype(out["dtype"], np.integer) and out_scale <= 0:
        raise ValueError("Invalid output quantization scale.")

    int8_raw = []
    for i, image in enumerate(x, 1):
        tensor = image[None, ...]
        if np.issubdtype(inp["dtype"], np.integer):
            limits = np.iinfo(inp["dtype"])
            tensor = np.clip(
                np.rint(tensor / in_scale + in_zero),
                limits.min, limits.max,
            ).astype(inp["dtype"])
        else:
            tensor = tensor.astype(inp["dtype"])

        interpreter.set_tensor(inp["index"], tensor)
        interpreter.invoke()
        result = interpreter.get_tensor(out["index"])

        if np.issubdtype(out["dtype"], np.integer):
            result = (
                result.astype(np.float32) - out_zero
            ) * out_scale
        else:
            result = result.astype(np.float32)

        int8_raw.append(result[0])

        if i % 50 == 0 or i == len(x):
            print(f"Processed {i}/{len(x)}")

    int8_metrics = get_metrics(
        np.stack(int8_raw), ids, ground_truth
    )

    results = {
        "float_model": str(FLOAT_MODEL),
        "int8_model": str(INT8_MODEL),
        "float_metrics": float_metrics,
        "int8_metrics": int8_metrics,
        "int8_minus_float": {
            key: int8_metrics[key] - float_metrics[key]
            for key in (
                "ap50",
                "precision_at_0_25",
                "recall_at_0_25",
            )
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print("\n===== FLOAT VS INT8 RESULTS =====")
    print(json.dumps(results, indent=2))
    print("\nSaved:", OUT_PATH)


if __name__ == "__main__":
    main()
