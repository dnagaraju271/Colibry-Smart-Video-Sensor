from pathlib import Path
import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_dense_detector import load_split
from train_single_slot_detector import to_single_slot
from grid_target_utils import (
    GRID_ROWS, GRID_COLS, VALUES_PER_SLOT
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    ROOT / "runs/single_slot_detector_training"
    / "single_slot_person_detector_trained.h5"
)

def component_losses(y, p):
    obj = y[..., 0]
    logits = p[..., 0]
    prob = tf.sigmoid(logits)

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=obj, logits=logits
    )
    p_t = obj * prob + (1.0 - obj) * (1.0 - prob)
    alpha = obj * 0.75 + (1.0 - obj) * 0.25
    focal = alpha * tf.square(1.0 - p_t) * bce

    count = tf.reduce_sum(obj, axis=[1, 2])
    obj_loss = tf.reduce_mean(
        tf.reduce_sum(focal, axis=[1, 2])
        / tf.maximum(count, 1.0)
    )

    coords = tf.sigmoid(p[..., 1:5])
    error = tf.abs(coords - y[..., 1:5])
    delta = 0.1
    huber = tf.where(
        error <= delta,
        0.5 * tf.square(error),
        delta * (error - 0.5 * delta),
    )
    mask = obj[..., None]
    denom = tf.maximum(tf.reduce_sum(obj) * 4.0, 1.0)
    box_loss = tf.reduce_sum(huber * mask) / denom

    return obj_loss, box_loss


def main():
    model = keras.models.load_model(str(MODEL_PATH), compile=False)

    x, y_original = load_split("train")
    counts = y_original[..., 0::VALUES_PER_SLOT].sum(axis=(1, 2, 3))
    positive_ids = np.flatnonzero(counts > 0)
    empty_ids = np.flatnonzero(counts == 0)

    rng = np.random.default_rng(42)
    rng.shuffle(positive_ids)
    rng.shuffle(empty_ids)

    ids = np.concatenate([positive_ids[:8], empty_ids[:2]])
    xb = tf.convert_to_tensor(x[ids], dtype=tf.float32)
    yb = tf.convert_to_tensor(
        to_single_slot(y_original[ids]), dtype=tf.float32
    )

    head = model.layers[-1]
    kernel, bias = head.trainable_weights

    with tf.GradientTape(persistent=True) as tape:
        pred = model(xb, training=False)
        objectness_loss, box_loss = component_losses(yb, pred)
        total_loss = objectness_loss + 5.0 * box_loss

    print("\n=== LOSS COMPONENTS ===")
    print("Objectness loss:", float(objectness_loss))
    print("Box loss before x5 weighting:", float(box_loss))
    print("Total loss:", float(total_loss))

    for name, value in [
        ("objectness", objectness_loss),
        ("box", box_loss),
        ("total", total_loss),
    ]:
        gk, gb = tape.gradient(value, [kernel, bias])
        print(f"\n{name} gradient norms by output channel [obj,x,y,w,h]:")
        print("Kernel:", np.sqrt(np.sum(np.square(gk.numpy()), axis=(0, 1, 2))).tolist())
        print("Bias:", np.abs(gb.numpy()).tolist())

    del tape

    positive = yb.numpy()[..., 0] > 0.5
    target_coords = yb.numpy()[..., 1:5][positive]
    pred_coords = tf.sigmoid(pred[..., 1:5]).numpy()[positive]

    print("\n=== COORDINATE CHECK ===")
    print("Target means [x,y,w,h]:",
          target_coords.mean(axis=0).tolist())
    print("Prediction means [x,y,w,h]:",
          pred_coords.mean(axis=0).tolist())
    print("Coordinate MAE [x,y,w,h]:",
          np.mean(np.abs(pred_coords - target_coords), axis=0).tolist())

    print("\nDiagnostic finished. No model was modified or saved.")


if __name__ == "__main__":
    main()
