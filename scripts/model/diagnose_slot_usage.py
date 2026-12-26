from pathlib import Path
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

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

def inspect(model, split):
    x, y = load_split(split)
    raw = model.predict(x, batch_size=8, verbose=0)

    shape = (
        -1, GRID_ROWS, GRID_COLS,
        SLOTS_PER_CELL, VALUES_PER_SLOT
    )
    pred = raw.reshape(shape)
    target = y.reshape(shape)

    scores = sigmoid(pred[..., 0])
    obj = target[..., 0] > 0.5

    occupancy = obj.sum(axis=-1)
    total_boxes = int(obj.sum())
    occupied_cells = int((occupancy > 0).sum())

    print(f"\n=== {split.upper()} SLOT USAGE ===")
    print("Total person boxes:", total_boxes)
    print("Occupied grid cells:", occupied_cells)
    print("Extra boxes in cells with multiple people:",
          total_boxes - occupied_cells)
    print("Maximum people assigned to one cell:", int(occupancy.max()))

    print("Cells by occupancy:")
    for n in range(SLOTS_PER_CELL + 1):
        print(f"  {n} people: {int((occupancy == n).sum())}")

    print("\nPredictions by slot:")
    for s in range(SLOTS_PER_CELL):
        mask = obj[..., s]
        positive_scores = scores[..., s][mask]
        background_scores = scores[..., s][~mask]

        print(f"\nSlot {s}:")
        print("  Positive target count:", int(mask.sum()))
        if len(positive_scores):
            print("  Positive mean confidence:",
                  float(positive_scores.mean()))
            print("  Positive max confidence:",
                  float(positive_scores.max()))
        else:
            print("  Positive confidence: no positive targets")

        print("  Background mean confidence:",
              float(background_scores.mean()))
        print("  Background 99th percentile:",
              float(np.percentile(background_scores, 99)))

def main():
    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    print("Loaded trained model:", MODEL_PATH)
    for split in ("train", "val"):
        inspect(model, split)
    print("\nSlot diagnostic complete. No models were changed.")

if __name__ == "__main__":
    main()
