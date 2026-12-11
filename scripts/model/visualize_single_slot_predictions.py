from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tf_keras as keras

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_1000/processed"
MODEL_PATH = (
    ROOT / "runs/single_slot_detector_training"
    / "single_slot_person_detector_trained.h5"
)
OUT_PATH = (
    ROOT / "runs/single_slot_detector_training"
    / "visual_diagnostic.png"
)

ROWS, COLS = 32, 40
CONF_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 10


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def read_labels(path):
    boxes = []
    content = path.read_text().strip()

    if content:
        for line in content.splitlines():
            cls, cx, cy, w, h = map(float, line.split())
            if int(cls) != 0:
                continue
            boxes.append((
                max(0, cx - w / 2),
                max(0, cy - h / 2),
                min(1, cx + w / 2),
                min(1, cy + h / 2),
            ))
    return boxes


def decode_boxes(prediction):
    # One prediction per grid cell: objectness, x, y, width, height.
    values = sigmoid(prediction[..., 1:5]).reshape(-1, 4)
    scores = sigmoid(prediction[..., 0]).reshape(-1)

    rows, cols = np.indices((ROWS, COLS))
    rows = rows.reshape(-1)
    cols = cols.reshape(-1)

    cx = (cols + values[:, 0]) / COLS
    cy = (rows + values[:, 1]) / ROWS
    w, h = values[:, 2], values[:, 3]

    boxes = np.stack([
        np.clip(cx - w / 2, 0, 1),
        np.clip(cy - h / 2, 0, 1),
        np.clip(cx + w / 2, 0, 1),
        np.clip(cy + h / 2, 0, 1),
    ], axis=1)

    return boxes, scores


def nms(boxes, scores):
    order = np.argsort(scores)[::-1]
    kept = []

    while len(order) > 0 and len(kept) < MAX_DETECTIONS:
        current = order[0]
        kept.append(current)

        if len(order) == 1:
            break

        rest = order[1:]
        x1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[current, 3], boxes[rest, 3])

        intersection = (
            np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        )

        area_current = (
            max(0, boxes[current, 2] - boxes[current, 0])
            * max(0, boxes[current, 3] - boxes[current, 1])
        )
        area_rest = (
            np.maximum(0, boxes[rest, 2] - boxes[rest, 0])
            * np.maximum(0, boxes[rest, 3] - boxes[rest, 1])
        )

        iou = intersection / np.maximum(
            area_current + area_rest - intersection, 1e-9
        )
        order = rest[iou <= NMS_IOU_THRESHOLD]

    return kept


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    candidates = []
    labels_dir = DATASET / "labels/train"
    images_dir = DATASET / "images/train"

    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = images_dir / f"{label_path.stem}.png"
        if image_path.exists():
            boxes = read_labels(label_path)
            if boxes:
                candidates.append((image_path, boxes))

    if len(candidates) < 6:
        raise RuntimeError("Fewer than six human-labelled images found.")

    rng = np.random.default_rng(42)
    indices = np.sort(rng.choice(len(candidates), size=6, replace=False))
    selected = [candidates[i] for i in indices]

    model = keras.models.load_model(str(MODEL_PATH), compile=False)

    tile_w, tile_h = 480, 420
    canvas = Image.new("RGB", (tile_w * 3, tile_h * 2), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    total_kept = 0
    print("Confidence threshold:", CONF_THRESHOLD)

    for i, (image_path, gt_boxes) in enumerate(selected):
        with Image.open(image_path) as source:
            original = np.asarray(
                source.convert("L"), dtype=np.float32
            ) / 255.0
            image = source.convert("L").resize(
                (480, 384), Image.Resampling.NEAREST
            ).convert("RGB")

        output = model.predict(original[None, ..., None], verbose=0)[0]
        prediction = output.reshape(ROWS, COLS, 5)

        boxes, scores = decode_boxes(prediction)

        # Discard low-confidence predictions before drawing anything.
        eligible = np.flatnonzero(scores >= CONF_THRESHOLD)
        kept = []

        if len(eligible):
            filtered_boxes = boxes[eligible]
            filtered_scores = scores[eligible]
            local_kept = nms(filtered_boxes, filtered_scores)
            kept = [
                (int(eligible[j]), float(scores[eligible[j]]))
                for j in local_kept
            ]

        total_kept += len(kept)
        cell_draw = ImageDraw.Draw(image)

        # Green outlines: existing dataset annotations for people.
        for x1, y1, x2, y2 in gt_boxes:
            cell_draw.rectangle(
                (int(x1 * 480), int(y1 * 384),
                 int(x2 * 480), int(y2 * 384)),
                outline="#00d000",
                width=2,
            )

        # Red outlines: only thresholded, NMS-filtered model predictions.
        for idx, confidence in kept:
            x1, y1, x2, y2 = boxes[idx]
            coords = (
                int(x1 * 480), int(y1 * 384),
                int(x2 * 480), int(y2 * 384),
            )
            cell_draw.rectangle(coords, outline="red", width=2)
            cell_draw.text(
                (coords[0], max(0, coords[1] - 11)),
                f"{confidence:.2f}",
                fill="red",
                font=font,
            )

        if not kept:
            cell_draw.text(
                (8, 8),
                "No predictions above threshold",
                fill="yellow",
                font=font,
            )

        x_pos = (i % 3) * tile_w
        y_pos = (i // 3) * tile_h
        canvas.paste(image, (x_pos, y_pos + 24))
        draw.text(
            (x_pos + 6, y_pos + 5),
            f"{image_path.name} | GT people: {len(gt_boxes)}"
            f" | Predictions: {len(kept)}",
            fill="black",
            font=font,
        )

        print(
            image_path.name,
            "| ground-truth people:", len(gt_boxes),
            "| predictions kept:", len(kept),
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PATH)

    print("\nTotal predictions kept across six images:", total_kept)
    print("Saved one diagnostic image:", OUT_PATH)


if __name__ == "__main__":
    main()
