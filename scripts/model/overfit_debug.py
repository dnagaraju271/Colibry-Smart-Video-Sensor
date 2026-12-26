from pathlib import Path

import numpy as np
import tf_keras as keras

from train_dense_detector import (
    dense_detector_loss,
    load_split,
    INITIAL_MODEL,
    VALUES_PER_SLOT,
)

ROOT = Path(__file__).resolve().parents[2]

# Load the existing training data and its encoded targets.
x, y = load_split("train")

# Select 8 positive images and 2 empty-label images.
box_counts = y[..., 0::VALUES_PER_SLOT].sum(axis=(1, 2, 3))
positive_ids = np.where(box_counts > 0)[0]
empty_ids = np.where(box_counts == 0)[0]

if len(positive_ids) < 8 or len(empty_ids) < 2:
    raise RuntimeError("Not enough positive or empty images for this test.")

selected = np.concatenate([positive_ids[:8], empty_ids[:2]])
x_small = x[selected]
y_small = y[selected]

print("\nSelected images:", len(selected))
print("Positive images:", int(np.sum(box_counts[selected] > 0)))
print("Empty images:", int(np.sum(box_counts[selected] == 0)))
print("Person boxes:", int(box_counts[selected].sum()))

# Always start from the original compiler-tested model, not the
# previously trained checkpoint.
model = keras.models.load_model(str(INITIAL_MODEL), compile=False)

# Start person confidence relatively low.
last_layer = model.layers[-1]
kernel, bias = last_layer.get_weights()
bias[0::VALUES_PER_SLOT] = -4.0
last_layer.set_weights([kernel, bias])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=dense_detector_loss,
)

history = model.fit(
    x_small,
    y_small,
    epochs=100,
    batch_size=2,
    shuffle=True,
    verbose=0,
)

losses = history.history["loss"]
print("\nInitial training loss:", float(losses[0]))
print("Final training loss:", float(losses[-1]))
print("Best training loss:", float(min(losses)))

# Inspect confidence on this same small set.
raw = model.predict(x_small, batch_size=2, verbose=0)
scores = 1.0 / (
    1.0 + np.exp(-np.clip(raw[..., 0::VALUES_PER_SLOT], -50, 50))
)
target_obj = y_small[..., 0::VALUES_PER_SLOT]

pos_scores = scores[target_obj == 1]
neg_scores = scores[target_obj == 0]

def report(name, values):
    print(f"\n{name}: {len(values)} slots")
    print("Mean confidence:", float(values.mean()))
    print("Median confidence:", float(np.median(values)))
    print("Fraction >= 0.50:", float(np.mean(values >= 0.50)))
    print("Fraction >= 0.25:", float(np.mean(values >= 0.25)))

report("Person slots", pos_scores)
report("Empty slots", neg_scores)

print("\nDebug test complete. The original saved model was not changed.")
