import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_diverse_160_giou import load_manifest_data
from train_single_slot_detector import build_model

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = (
    ROOT / "runs/dataset_analysis"
    / "train_diverse_160_manifest_v2.csv"
)

np.random.seed(46)
tf.random.set_seed(46)


def objectness_only_loss(y_true, y_pred):
    obj = y_true[..., 0]
    logits = y_pred[..., 0]

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=obj,
        logits=logits,
    )

    positive_count = tf.reduce_sum(obj, axis=[1, 2])
    negative_count = tf.reduce_sum(1.0 - obj, axis=[1, 2])

    positive_loss = (
        tf.reduce_sum(bce * obj, axis=[1, 2])
        / tf.maximum(positive_count, 1.0)
    )
    negative_loss = (
        tf.reduce_sum(bce * (1.0 - obj), axis=[1, 2])
        / tf.maximum(negative_count, 1.0)
    )

    # Balance positive and negative supervision per image.
    return tf.reduce_mean(positive_loss + negative_loss)


def main():
    with MANIFEST.open(newline="") as f:
        manifest_rows = list(csv.DictReader(f))

    x, y = load_manifest_data()

    if len(x) != len(manifest_rows):
        raise RuntimeError("Manifest and loaded data lengths differ.")

    singles = [
        r for r in manifest_rows
        if r["count_group"] == "one_person"
    ]
    small = sorted(
        [r for r in singles if r["median_size_group"] == "small"],
        key=lambda r: r["image_id"],
    )
    large = sorted(
        [r for r in singles if r["median_size_group"] == "large"],
        key=lambda r: r["image_id"],
    )
    empties = sorted(
        [r for r in manifest_rows if r["count_group"] == "empty"],
        key=lambda r: int(r["brightness_bin"]),
    )

    if not small or not large or len(empties) < 2:
        raise RuntimeError("Required image groups are missing.")

    selected = [small[0], large[-1], empties[0], empties[-1]]
    ids = [r["image_id"] for r in selected]

    if len(set(ids)) != 4:
        raise RuntimeError("Selected image IDs are not unique.")

    lookup = {r["image_id"]: i for i, r in enumerate(manifest_rows)}
    indices = [lookup[image_id] for image_id in ids]

    xb = x[indices]
    # Only objectness targets are used by the loss.
    y_obj = y[indices, ..., :1]

    print("\n=== OBJECTNESS-ONLY FOUR-IMAGE TEST ===")
    for r in selected:
        print(
            r["image_id"],
            "| scene:", r["count_group"],
            "| size:", r["median_size_group"],
            "| brightness bin:", r["brightness_bin"],
        )

    print("Unique images:", len(set(ids)))
    print("Images with people:", int(np.sum(y_obj.sum(axis=(1, 2, 3)) > 0)))
    print("Empty images:", int(np.sum(y_obj.sum(axis=(1, 2, 3)) == 0)))

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.legacy.Adam(learning_rate=5e-4),
        loss=objectness_only_loss,
    )

    history = model.fit(
        xb,
        y_obj,
        epochs=300,
        batch_size=2,
        shuffle=True,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="loss",
                patience=35,
                restore_best_weights=True,
                verbose=1,
            )
        ],
        verbose=0,
    )

    raw = model.predict(xb, batch_size=2, verbose=0)
    scores = 1.0 / (
        1.0 + np.exp(-np.clip(raw[..., 0], -50, 50))
    )

    positive = y_obj[..., 0] > 0.5
    negative = ~positive

    print("\nInitial loss:", float(history.history["loss"][0]))
    print("Best recorded loss:", float(min(history.history["loss"])))
    print("Final recorded loss:", float(history.history["loss"][-1]))

    for name, values in [
        ("Person cells", scores[positive]),
        ("Background cells", scores[negative]),
    ]:
        print(f"\n{name}:")
        print("Mean confidence:", float(values.mean()))
        print("Median confidence:", float(np.median(values)))
        print("Maximum confidence:", float(values.max()))
        print("Count >= 0.25:", int(np.sum(values >= 0.25)))
        print("Count >= 0.50:", int(np.sum(values >= 0.50)))

    print("\nTemporary experiment only. No model was saved.")


if __name__ == "__main__":
    main()
