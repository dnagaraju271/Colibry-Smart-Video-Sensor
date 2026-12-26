import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_diverse_160_giou import (
    load_manifest_data,
    giou_detection_loss,
)
from train_single_slot_detector import build_model
from grid_target_utils import GRID_ROWS, GRID_COLS

np.random.seed(44)
tf.random.set_seed(44)


def main():
    x, y = load_manifest_data()

    counts = y[..., 0].sum(axis=(1, 2))
    positive_ids = np.flatnonzero(counts > 0)
    empty_ids = np.flatnonzero(counts == 0)

    rng = np.random.default_rng(44)
    rng.shuffle(positive_ids)
    rng.shuffle(empty_ids)

    ids = np.concatenate([positive_ids[:2], empty_ids[:2]])
    xb, yb = x[ids], y[ids]

    print("\n=== FOUR-IMAGE SANITY TEST ===")
    print("Selected unique images:", len(set(ids.tolist())))
    print("Images with people:", int(np.sum(counts[ids] > 0)))
    print("Empty images:", int(np.sum(counts[ids] == 0)))
    print("Person target cells:", int(yb[..., 0].sum()))

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.legacy.Adam(learning_rate=1e-3),
        loss=giou_detection_loss,
    )

    history = model.fit(
        xb, yb,
        epochs=250,
        batch_size=2,
        shuffle=True,
        verbose=0,
    )

    p = model.predict(xb, batch_size=2, verbose=0)
    p = p.reshape(-1, GRID_ROWS, GRID_COLS, 5)

    scores = 1 / (1 + np.exp(-np.clip(p[..., 0], -50, 50)))
    positive = yb[..., 0] > 0.5
    negative = ~positive

    print("Initial loss:", float(history.history["loss"][0]))
    print("Best loss:", float(min(history.history["loss"])))
    print("Final loss:", float(history.history["loss"][-1]))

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

    print("\nTemporary test only. No model was saved.")


if __name__ == "__main__":
    main()
