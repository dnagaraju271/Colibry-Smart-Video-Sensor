from pathlib import Path
import json

import numpy as np
import tensorflow as tf
import tf_keras as keras

import evaluate_fresh_coco_24px as evaluator
import compare_float_int8_validation as metric_helper

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_hardneg/processed"
MODEL_IN = ROOT / "runs/mobilenet_npu_deeper/mobilenet_v1_stride16.h5"
RUN = ROOT / "runs/mobilenet_npu_deeper_training_v2"

ROWS, COLS, VALUES = 8, 10, 5
MIN_HEIGHT = 24
BATCH = 8
SEED = 57
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 25
LEARNING_RATE = 1e-4


def load_records(split):
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    images = {p.stem: p for p in image_dir.glob("*.png")}
    labels = {p.stem: p for p in label_dir.glob("*.txt")}

    if not images or set(images) != set(labels):
        raise RuntimeError(
            f"Dataset mismatch for {split}: "
            f"{len(images)} images and {len(labels)} labels"
        )

    return [(k, images[k], labels[k]) for k in sorted(images)]


def encode_labels(path):
    target = np.zeros((ROWS, COLS, VALUES), dtype=np.float32)
    cells = {}

    content = path.read_text().strip()
    if content:
        for line in content.splitlines():
            cls, cx, cy, width, height = map(float, line.split())

            if cls != 0 or height * 128 < MIN_HEIGHT:
                continue

            row = min(int(cy * ROWS), ROWS - 1)
            col = min(int(cx * COLS), COLS - 1)

            cells.setdefault((row, col), []).append(
                (width * height, cx, cy, width, height)
            )

    # One output box per cell; keep the largest visible person.
    for (row, col), candidates in cells.items():
        candidates.sort(key=lambda b: (-b[0], b[2], b[1]))
        _, cx, cy, width, height = candidates[0]

        target[row, col] = (
            1.0,
            np.clip(cx * COLS - col, 0.0, 1.0),
            np.clip(cy * ROWS - row, 0.0, 1.0),
            width,
            height,
        )

    return target


def load_split(split):
    records = load_records(split)
    xs, ys = [], []

    for i, (image_id, image_path, label_path) in enumerate(records, 1):
        with keras.utils.PIL_to_numpy if False else open("/dev/null", "r"):
            pass

        from PIL import Image
        with Image.open(image_path) as im:
            gray = np.asarray(im.convert("L"), dtype=np.uint8)

        if gray.shape != (128, 160):
            raise ValueError(f"Unexpected image dimensions: {image_path}")

        xs.append(gray[..., None].astype(np.float32) / 255.0)
        ys.append(encode_labels(label_path))

    return (
        np.stack(xs).astype(np.float32),
        np.stack(ys).astype(np.float32),
        [r[0] for r in records],
    )


def detector_loss(y_true, y_pred):
    obj = y_true[..., 0]
    logits = y_pred[..., 0]

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=obj, logits=logits
    )

    pos_count = tf.reduce_sum(obj, axis=[1, 2])
    neg_count = tf.reduce_sum(1.0 - obj, axis=[1, 2])

    pos_loss = (
        tf.reduce_sum(bce * obj, axis=[1, 2])
        / tf.maximum(pos_count, 1.0)
    )
    neg_loss = (
        tf.reduce_sum(bce * (1.0 - obj), axis=[1, 2])
        / tf.maximum(neg_count, 1.0)
    )
    object_loss = tf.reduce_mean(pos_loss + neg_loss)

    true_v = y_true[..., 1:5]
    pred_v = tf.sigmoid(y_pred[..., 1:5])

    rows = tf.cast(tf.range(ROWS)[None, :, None], tf.float32)
    cols = tf.cast(tf.range(COLS)[None, None, :], tf.float32)

    tx = (cols + true_v[..., 0]) / COLS
    ty = (rows + true_v[..., 1]) / ROWS
    tw, th = true_v[..., 2], true_v[..., 3]

    px = (cols + pred_v[..., 0]) / COLS
    py = (rows + pred_v[..., 1]) / ROWS
    pw, ph = pred_v[..., 2], pred_v[..., 3]

    tx1, ty1 = tf.clip_by_value(tx - tw / 2, 0., 1.), tf.clip_by_value(ty - th / 2, 0., 1.)
    tx2, ty2 = tf.clip_by_value(tx + tw / 2, 0., 1.), tf.clip_by_value(ty + th / 2, 0., 1.)
    px1, py1 = tf.clip_by_value(px - pw / 2, 0., 1.), tf.clip_by_value(py - ph / 2, 0., 1.)
    px2, py2 = tf.clip_by_value(px + pw / 2, 0., 1.), tf.clip_by_value(py + ph / 2, 0., 1.)

    inter = (
        tf.maximum(tf.minimum(tx2, px2) - tf.maximum(tx1, px1), 0.)
        * tf.maximum(tf.minimum(ty2, py2) - tf.maximum(ty1, py1), 0.)
    )
    area_t = (tx2 - tx1) * (ty2 - ty1)
    area_p = (px2 - px1) * (py2 - py1)
    union = area_t + area_p - inter
    iou = inter / (union + 1e-7)

    enclosing = (
        tf.maximum(tx2, px2) - tf.minimum(tx1, px1)
    ) * (
        tf.maximum(ty2, py2) - tf.minimum(ty1, py1)
    )
    giou = iou - (enclosing - union) / (enclosing + 1e-7)

    positives = tf.maximum(tf.reduce_sum(obj), 1.)
    giou_loss = tf.reduce_sum((1. - giou) * obj) / positives

    err = tf.abs(pred_v - true_v)
    huber = tf.where(err <= 0.1, 0.5 * tf.square(err), 0.1 * (err - 0.05))
    coord_loss = tf.reduce_sum(huber * obj[..., None]) / tf.maximum(
        tf.reduce_sum(obj) * 4., 1.
    )

    return object_loss + giou_loss + coord_loss


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def decode(raw):
    p = raw.reshape(ROWS, COLS, VALUES)
    scores = sigmoid(p[..., 0]).reshape(-1)
    b = sigmoid(p[..., 1:5])

    rr, cc = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")
    cx = (cc + b[..., 0]) / COLS
    cy = (rr + b[..., 1]) / ROWS
    w, h = b[..., 2], b[..., 3]

    boxes = np.stack(
        [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1
    ).reshape(-1, 4)
    boxes = np.clip(boxes, 0., 1.)

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & ((boxes[:, 3] - boxes[:, 1]) * 128 >= MIN_HEIGHT)
        & (scores >= 0.005)
    )
    boxes, scores = boxes[valid], scores[valid]

    if not len(scores):
        return np.empty((0, 4)), np.empty((0,))

    top_k = 300
    if len(scores) > top_k:
        idx = np.argpartition(scores, -top_k)[-top_k:]
        boxes, scores = boxes[idx], scores[idx]

    order = np.argsort(scores)[::-1]
    kept = []
    while len(order) and len(kept) < 100:
        idx = order[0]
        kept.append(idx)
        rem = order[1:]
        if not len(rem):
            break
        ious = evaluator.box_iou(boxes[idx], boxes[rem])
        order = rem[ious < 0.50]

    return boxes[kept], scores[kept]


def evaluate_ap(model, x_val, val_ids, gt):
    raw = model.predict(x_val, batch_size=BATCH, verbose=0)
    predictions = {
        image_id: decode(output)
        for image_id, output in zip(val_ids, raw)
    }
    return metric_helper.calculate_metrics(predictions, gt, val_ids)


def main():
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    RUN.mkdir(parents=True, exist_ok=True)

    if not MODEL_IN.is_file():
        raise FileNotFoundError(f"Compatible pretrained model missing: {MODEL_IN}")

    print("Loading training data...")
    x_train, y_train, _ = load_split("train")

    print("Loading validation data...")
    val_images, gt = evaluator.load_validation_data()
    val_ids = sorted(val_images)
    x_val = np.stack([val_images[k] for k in val_ids]).astype(np.float32)
    y_val_records = load_records("val")
    y_val_by_id = {image_id: encode_labels(label_path)
                   for image_id, _, label_path in y_val_records}
    y_val = np.stack([y_val_by_id[k] for k in val_ids]).astype(np.float32)

    model = keras.models.load_model(str(MODEL_IN), compile=False)

    # Calibrate the fresh detection head from training-set box statistics.
    # Keep the pretrained MobileNet backbone unchanged at initialization.
    head = model.get_layer("grid_predictions")
    kernel, _ = head.get_weights()

    positive = y_train[..., 0] > 0.5
    if not np.any(positive):
        raise RuntimeError("No positive training boxes found.")

    median_width = float(np.median(y_train[..., 3][positive]))
    median_height = float(np.median(y_train[..., 4][positive]))

    def logit(p):
        p = np.clip(p, 0.01, 0.99)
        return np.log(p / (1.0 - p))

    rng = np.random.default_rng(SEED + 1)
    kernel = rng.normal(0.0, 0.01, size=kernel.shape).astype(np.float32)
    bias = np.asarray([
        -3.0,                 # Conservative initial objectness
        0.0,                  # Cell-relative x offset: 0.5
        0.0,                  # Cell-relative y offset: 0.5
        logit(median_width),  # Training-set median normalized width
        logit(median_height), # Training-set median normalized height
    ], dtype=np.float32)
    head.set_weights([kernel, bias])

    print("Detection-head initialization:")
    print("  Training-set median box width:", median_width)
    print("  Training-set median box height:", median_height)
    print("  Initial output bias:", bias.tolist())
    print("Input:", model.input_shape, "Output:", model.output_shape)
    print("Parameters:", model.count_params())
    print("Training images:", len(x_train), "Validation images:", len(x_val))

    # Stage 1: train the detector head while protecting pretrained features.
    for layer in model.layers:
        layer.trainable = layer.name == "grid_predictions"

    model.compile(
        optimizer=keras.optimizers.legacy.Adam(learning_rate=1e-3),
        loss=detector_loss,
    )
    print("\nStage 1: train detection head")
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        batch_size=BATCH,
        epochs=HEAD_EPOCHS,
        shuffle=True,
        verbose=2,
    )

    # Stage 2: fine-tune convolutional weights while freezing BN statistics.
    for layer in model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
        elif layer.name != "grayscale_input":
            layer.trainable = True

    model.compile(
        optimizer=keras.optimizers.legacy.Adam(learning_rate=LEARNING_RATE),
        loss=detector_loss,
    )

    best_ap = -1.0
    best_epoch = 0
    wait = 0
    patience = 7
    history = []

    best_weights = RUN / "best.weights.h5"

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        result = model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            batch_size=BATCH,
            epochs=1,
            shuffle=True,
            verbose=2,
        )

        metrics = evaluate_ap(model, x_val, val_ids, gt)
        ap = float(metrics["ap50"])
        row = {
            "epoch": epoch,
            "train_loss": float(result.history["loss"][-1]),
            "val_loss": float(result.history["val_loss"][-1]),
            **metrics,
        }
        history.append(row)

        print(
            f"Fine-tune {epoch:02d}/{FINETUNE_EPOCHS}: "
            f"AP50={ap:.4f}, "
            f"P={metrics['precision_at_0_25']:.4f}, "
            f"R={metrics['recall_at_0_25']:.4f}"
        )

        if ap > best_ap:
            best_ap = ap
            best_epoch = epoch
            wait = 0
            model.save_weights(str(best_weights))
            (RUN / "best_metrics.json").write_text(
                json.dumps(metrics, indent=2)
            )
            print("  Saved best AP50 checkpoint.")
        else:
            wait += 1

        (RUN / "history.json").write_text(json.dumps(history, indent=2))

        if wait >= patience:
            print("Early stopping: validation AP50 has plateaued.")
            break

    model.load_weights(str(best_weights))
    model_path = RUN / "mobilenet_v1_person_detector.h5"
    model.save(str(model_path), include_optimizer=False)

    final_metrics = evaluate_ap(model, x_val, val_ids, gt)
    results = {
        "model": str(model_path),
        "training_images": len(x_train),
        "validation_images": len(val_ids),
        "parameters": int(model.count_params()),
        "best_finetune_epoch": best_epoch,
        "best_validation_ap50": best_ap,
        "metrics": final_metrics,
        "original_custom_model_ap50": 0.0530580656792439,
        "teacher_ap50_same_split": 0.7511843090528473,
        "note": (
            "Same held-out validation set and comparable detector metrics. "
            "Validation was used for checkpoint selection."
        ),
    }
    (RUN / "validation_metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\n===== MOBILENET DETECTOR RESULTS =====")
    print(json.dumps(results, indent=2))
    print("Saved:", model_path)


if __name__ == "__main__":
    main()
