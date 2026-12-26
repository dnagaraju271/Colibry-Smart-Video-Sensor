from pathlib import Path
import json
import sys

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "scripts" / "model"
sys.path.insert(0, str(MODEL_DIR))

import evaluate_fresh_coco_24px as ev

FLOAT_MODEL = ev.MODEL_PATH
INT8_MODEL = (
    ROOT / "runs/colibry_student_compile/quantized"
    / "visible_person_detector_int8.tflite"
)
OUT_PATH = (
    ROOT / "runs/colibry_student_compile"
    / "float_vs_int8_validation.json"
)


def calculate_metrics(predictions, ground_truth, image_ids):
    """Use the same AP50 and confidence-threshold metrics as the baseline."""
    all_gt = sum(len(ground_truth[k]) for k in image_ids)
    ranked = []

    for image_id in image_ids:
        boxes, scores = predictions[image_id]
        for box, score in zip(boxes, scores):
            ranked.append((float(score), image_id, box))

    ranked.sort(key=lambda item: item[0], reverse=True)

    matched = {
        k: np.zeros(len(ground_truth[k]), dtype=bool)
        for k in image_ids
    }
    tp, fp = [], []

    for score, image_id, box in ranked:
        gt = ground_truth[image_id]

        if len(gt) == 0:
            tp.append(0)
            fp.append(1)
            continue

        ious = ev.box_iou(box, gt)
        unmatched = np.flatnonzero(~matched[image_id])
        best = int(unmatched[np.argmax(ious[unmatched])]) if len(unmatched) else -1

        if best >= 0 and ious[best] >= ev.IOU_THRESHOLD:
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

        ap_points = []
        for r in np.linspace(0.0, 1.0, 101):
            eligible = precision[recall >= r]
            ap_points.append(float(eligible.max()) if len(eligible) else 0.0)
        ap50 = float(np.mean(ap_points))
    else:
        ap50 = 0.0

    tp_count = fp_count = fn_count = 0

    for image_id in image_ids:
        boxes, scores = predictions[image_id]
        gt = ground_truth[image_id]
        matched_gt = np.zeros(len(gt), dtype=bool)

        selected = np.where(scores >= ev.CONF_THRESHOLD)[0]
        selected = selected[np.argsort(scores[selected])[::-1]]

        for idx in selected:
            if len(gt) == 0:
                fp_count += 1
                continue

            ious = ev.box_iou(boxes[idx], gt)
            unmatched = np.flatnonzero(~matched_gt)
            best = int(unmatched[np.argmax(ious[unmatched])]) if len(unmatched) else -1

            if best >= 0 and ious[best] >= ev.IOU_THRESHOLD:
                matched_gt[best] = True
                tp_count += 1
            else:
                fp_count += 1

        fn_count += int((~matched_gt).sum())

    return {
        "validation_images": len(image_ids),
        "ground_truth_boxes": all_gt,
        "ap50": ap50,
        "precision_at_0_25": tp_count / max(tp_count + fp_count, 1),
        "recall_at_0_25": tp_count / max(tp_count + fn_count, 1),
        "true_positives": tp_count,
        "false_positives": fp_count,
        "false_negatives": fn_count,
    }


def main():
    for path in (FLOAT_MODEL, INT8_MODEL):
        if not path.is_file():
            raise FileNotFoundError(f"Required model not found: {path}")

    print("Loading held-out validation images...")
    images, ground_truth = ev.load_validation_data()
    image_ids = sorted(images)
    x = np.stack([images[k] for k in image_ids]).astype(np.float32)

    print(f"Validation images: {len(image_ids)}")
    print(f"Ground-truth boxes: {sum(len(ground_truth[k]) for k in image_ids)}")

    # Original float model: use the same Keras API as the existing evaluator.
    print("\nRunning original float model...")
    model = ev.keras.models.load_model(str(FLOAT_MODEL), compile=False)
    float_raw = model.predict(x, batch_size=8, verbose=1)

    float_predictions = {}
    for image_id, raw in zip(image_ids, float_raw):
        float_predictions[image_id] = ev.decode_and_nms(raw)

    float_metrics = calculate_metrics(
        float_predictions, ground_truth, image_ids
    )
    del model, float_raw

    # INT8 TFLite model: quantize inputs and dequantize outputs using
    # the quantization parameters stored in the model.
    print("\nRunning INT8 TFLite model...")
    interpreter = tf.lite.Interpreter(model_path=str(INT8_MODEL))
    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    input_scale, input_zero = inp["quantization"]
    output_scale, output_zero = out["quantization"]

    print("Input:", inp["shape"], inp["dtype"], inp["quantization"])
    print("Output:", out["shape"], out["dtype"], out["quantization"])

    if np.issubdtype(inp["dtype"], np.integer) and input_scale <= 0:
        raise ValueError("Invalid INT8 input scale")
    if np.issubdtype(out["dtype"], np.integer) and output_scale <= 0:
        raise ValueError("Invalid INT8 output scale")

    int8_predictions = {}

    for i, image_id in enumerate(image_ids):
        image = x[i:i + 1]

        if np.issubdtype(inp["dtype"], np.integer):
            limits = np.iinfo(inp["dtype"])
            image = np.clip(
                np.rint(image / input_scale + input_zero),
                limits.min, limits.max
            ).astype(inp["dtype"])
        else:
            image = image.astype(inp["dtype"])

        interpreter.set_tensor(inp["index"], image)
        interpreter.invoke()
        raw = interpreter.get_tensor(out["index"])

        if np.issubdtype(out["dtype"], np.integer):
            raw = (raw.astype(np.float32) - output_zero) * output_scale
        else:
            raw = raw.astype(np.float32)

        boxes, scores = ev.decode_and_nms(raw[0])
        int8_predictions[image_id] = (boxes, scores)

        if (i + 1) % 50 == 0 or i + 1 == len(image_ids):
            print(f"Processed {i + 1}/{len(image_ids)} images")

    int8_metrics = calculate_metrics(
        int8_predictions, ground_truth, image_ids
    )

    results = {
        "float_model": str(FLOAT_MODEL),
        "int8_model": str(INT8_MODEL),
        "method": (
            "Same validation images and detection evaluator; "
            "AP50 is 101-point interpolated AP at IoU 0.50."
        ),
        "float": float_metrics,
        "int8": int8_metrics,
        "int8_minus_float": {
            key: int8_metrics[key] - float_metrics[key]
            for key in (
                "ap50",
                "precision_at_0_25",
                "recall_at_0_25",
            )
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\n===== FLOAT VS INT8 VALIDATION =====")
    for name in ("float", "int8"):
        print(f"\n{name.upper()}")
        for key, value in results[name].items():
            print(f"  {key}: {value}")

    print("\nINT8 minus float:")
    for key, value in results["int8_minus_float"].items():
        print(f"  {key}: {value:+.6f}")

    print("\nSaved results:", OUT_PATH)


if __name__ == "__main__":
    main()
