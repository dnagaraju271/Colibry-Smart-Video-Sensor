from pathlib import Path
import csv

import numpy as np
import tf_keras as keras

from train_dense_detector import load_split
from grid_target_utils import (
    GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    ROOT / "runs/deeper_detector_training"
    / "dense_person_grid_detector_trained.h5"
)
HISTORY_PATH = ROOT / "runs/deeper_detector_training/history.csv"

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

def select_examples(x, y, max_positive=24, max_empty=8):
    counts = y[..., 0::VALUES_PER_SLOT].sum(axis=(1, 2, 3))
    positive = np.where(counts > 0)[0][:max_positive]
    empty = np.where(counts == 0)[0][:max_empty]
    ids = np.concatenate([positive, empty])
    return x[ids], y[ids]

def inspect_split(model, split):
    x, y = load_split(split)
    x, y = select_examples(x, y)
    raw = model.predict(x, batch_size=8, verbose=0)

    shape = (
        -1, GRID_ROWS, GRID_COLS,
        SLOTS_PER_CELL, VALUES_PER_SLOT
    )
    p = raw.reshape(shape)
    t = y.reshape(shape)

    logits = p[..., 0]
    scores = sigmoid(logits)
    positive = t[..., 0] > 0.5
    negative = ~positive

    print(f"\n=== {split.upper()} OUTPUTS ===")
    print("Diagnostic images:", len(x))
    print("Person slots:", int(positive.sum()))

    for name, values in [
        ("All objectness logits", logits),
        ("Positive-slot logits", logits[positive]),
        ("Background-slot logits", logits[negative]),
        ("All objectness probabilities", scores),
        ("Positive-slot probabilities", scores[positive]),
        ("Background probabilities", scores[negative]),
        ("All coordinate probabilities", sigmoid(p[..., 1:5])),
    ]:
        print(
            f"{name}: mean={float(values.mean()):.5f}, "
            f"std={float(values.std()):.5f}, "
            f"min={float(values.min()):.5f}, "
            f"max={float(values.max()):.5f}"
        )

    print(
        "Per-image maximum confidence:",
        np.round(scores.max(axis=(1, 2, 3)), 4).tolist()
    )

    # Check whether intermediate feature maps vary across images.
    layer_names = [
        "stem_conv",
        "downsample_depthwise",
        "pointwise_1",
        "depthwise_1",
        "pointwise_2",
        "depthwise_6",
        "pointwise_7",
        "grid_predictions",
    ]
    available = {layer.name for layer in model.layers}
    layer_names = [name for name in layer_names if name in available]

    if layer_names:
        probe = keras.Model(
            inputs=model.input,
            outputs=[model.get_layer(name).output for name in layer_names],
        )
        outputs = probe.predict(x[:8], batch_size=8, verbose=0)
        if not isinstance(outputs, list):
            outputs = [outputs]

        print("Feature-map activation standard deviations:")
        for name, activation in zip(layer_names, outputs):
            print(
                f"  {name}: overall std={float(activation.std()):.6f}, "
                f"mean abs={float(np.abs(activation).mean()):.6f}"
            )

def main():
    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    print("Model:", MODEL_PATH)
    print("Parameters:", model.count_params())

    head_kernel, head_bias = model.layers[-1].get_weights()
    print("\nObjectness output biases, one per slot:")
    print(head_bias[0::VALUES_PER_SLOT].tolist())

    print("Objectness output-kernel norms, one per slot:")
    print([
        float(np.linalg.norm(head_kernel[..., i]))
        for i in range(0, SLOTS_PER_CELL * VALUES_PER_SLOT,
                       VALUES_PER_SLOT)
    ])

    for split in ("train", "val"):
        inspect_split(model, split)

    print("\n=== TRAINING HISTORY ===")
    if HISTORY_PATH.exists():
        with HISTORY_PATH.open(newline="") as f:
            rows = list(csv.DictReader(f))
        print("Epochs recorded:", len(rows))
        for row in rows[-5:]:
            print(row)
    else:
        print("History file not found:", HISTORY_PATH)

    print("\nDiagnostic complete. No model files were changed.")

if __name__ == "__main__":
    main()
