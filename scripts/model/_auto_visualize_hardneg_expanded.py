from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tf_keras as keras

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/model"))

import _auto_eval_hardneg_expanded as evaluator

MODEL_PATH = (
    ROOT / "runs/fresh_coco_hardneg_expanded_training"
    / "visible_person_detector.h5"
)
OUT_PATH = (
    ROOT / "runs/fresh_coco_hardneg_expanded_training/visualizations"
    / "visible_person_examples.png"
)

CONF_THRESHOLD = 0.25
MAX_SHOWN = 10
SCALE = 3
CELL_W = 480
IMAGE_H = 384
HEADER_H = 30
FOOTER_H = 42
CELL_H = HEADER_H + IMAGE_H + FOOTER_H


def match_stats(gt, boxes, scores):
    selected = np.flatnonzero(scores >= CONF_THRESHOLD)
    selected = selected[np.argsort(scores[selected])[::-1]]

    matched = np.zeros(len(gt), dtype=bool)
    tp = fp = 0

    for idx in selected:
        if len(gt) == 0:
            fp += 1
            continue

        ious = evaluator.box_iou(boxes[idx], gt)
        unmatched = np.flatnonzero(~matched)
        best = int(unmatched[np.argmax(ious[unmatched])]) if len(unmatched) else -1

        if best >= 0 and ious[best] >= 0.50:
            matched[best] = True
            tp += 1
        else:
            fp += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": int((~matched).sum()),
        "pred_count": len(selected),
    }


def choose_examples(records):
    positive = [r for r in records if r["gt_count"] > 0]
    negative = [r for r in records if r["gt_count"] == 0]

    chosen = []

    # One example with correct matches, one with many false detections,
    # and one with missed ground-truth people.
    positive_rankings = [
        sorted(positive, key=lambda r: (-r["stats"]["tp"], r["stats"]["fp"])),
        sorted(positive, key=lambda r: (-r["stats"]["fp"], -r["stats"]["fn"])),
        sorted(positive, key=lambda r: (-r["stats"]["fn"], -r["stats"]["fp"])),
    ]

    for ranking in positive_rankings:
        item = next((r for r in ranking if r not in chosen), None)
        if item is not None:
            chosen.append(item)

    # Three negative images with the most false predictions.
    for item in sorted(
        negative, key=lambda r: -r["stats"]["pred_count"]
    ):
        if item not in chosen:
            chosen.append(item)
        if len(chosen) == 6:
            break

    # Backfill if any category contained too few examples.
    for item in sorted(records, key=lambda r: -r["stats"]["fp"]):
        if item not in chosen:
            chosen.append(item)
        if len(chosen) == 6:
            break

    if len(chosen) != 6:
        raise RuntimeError("Could not find six validation examples.")

    return chosen


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    images, ground_truth = evaluator.load_validation_data()
    image_ids = sorted(images)

    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    x = np.stack([images[k] for k in image_ids])
    outputs = model.predict(x, batch_size=8, verbose=1)

    records = []
    for image_id, raw in zip(image_ids, outputs):
        boxes, scores = evaluator.decode_and_nms(raw)
        gt = ground_truth[image_id]

        records.append({
            "image_id": image_id,
            "boxes": boxes,
            "scores": scores,
            "gt": gt,
            "gt_count": len(gt),
            "stats": match_stats(gt, boxes, scores),
        })

    chosen = choose_examples(records)

    canvas = Image.new(
        "RGB",
        (CELL_W * 3, 35 + CELL_H * 2),
        (30, 30, 30),
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (10, 10),
        "Fresh COCO validation | GT: green | Predictions: red | "
        "confidence >= 0.25 | NMS",
        fill="white",
        font=font,
    )

    for i, rec in enumerate(chosen):
        col, row = i % 3, i // 3
        ox = col * CELL_W
        oy = 35 + row * CELL_H

        stats = rec["stats"]
        header = (
            f"ID {rec['image_id']} | GT {rec['gt_count']} | "
            f"TP {stats['tp']} FP {stats['fp']} FN {stats['fn']}"
        )
        draw.text((ox + 8, oy + 8), header, fill="white", font=font)

        gray = np.clip(images[rec["image_id"]][..., 0] * 255, 0, 255)
        image = Image.fromarray(gray.astype(np.uint8)).convert("RGB")
        image = image.resize((CELL_W, IMAGE_H), Image.Resampling.NEAREST)
        canvas.paste(image, (ox, oy + HEADER_H))

        # Draw ground truth first in green.
        for box in rec["gt"]:
            x1, y1, x2, y2 = box
            coords = (
                ox + x1 * CELL_W,
                oy + HEADER_H + y1 * IMAGE_H,
                ox + x2 * CELL_W,
                oy + HEADER_H + y2 * IMAGE_H,
            )
            draw.rectangle(coords, outline=(0, 255, 0), width=3)

        # Draw up to ten highest-confidence post-NMS predictions in red.
        candidates = np.flatnonzero(rec["scores"] >= CONF_THRESHOLD)
        candidates = candidates[
            np.argsort(rec["scores"][candidates])[::-1]
        ][:MAX_SHOWN]

        for idx in candidates:
            x1, y1, x2, y2 = rec["boxes"][idx]
            coords = (
                ox + x1 * CELL_W,
                oy + HEADER_H + y1 * IMAGE_H,
                ox + x2 * CELL_W,
                oy + HEADER_H + y2 * IMAGE_H,
            )
            draw.rectangle(coords, outline=(255, 40, 40), width=3)

        shown = len(candidates)
        draw.text(
            (ox + 8, oy + HEADER_H + IMAGE_H + 8),
            f"Showing {shown} highest-confidence predictions (maximum 10)",
            fill="white",
            font=font,
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PATH)
    print("\nSaved six-image composite:", OUT_PATH)


if __name__ == "__main__":
    main()
