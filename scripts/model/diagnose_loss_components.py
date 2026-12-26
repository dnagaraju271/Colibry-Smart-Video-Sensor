import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_dense_detector import (
    INITIAL_MODEL,
    VALUES_PER_SLOT,
    GRID_ROWS,
    GRID_COLS,
    SLOTS_PER_CELL,
    dense_detector_loss,
    load_split,
)

x, y = load_split("train")
box_counts = y[..., 0::VALUES_PER_SLOT].sum(axis=(1, 2, 3))
positive_ids = np.where(box_counts > 0)[0]
empty_ids = np.where(box_counts == 0)[0]

if len(positive_ids) < 2 or len(empty_ids) < 1:
    raise RuntimeError("Not enough positive and empty images.")

indices = [positive_ids[0], positive_ids[1], empty_ids[0]]
xb = tf.convert_to_tensor(x[indices], dtype=tf.float32)
yb = tf.convert_to_tensor(y[indices], dtype=tf.float32)

model = keras.models.load_model(str(INITIAL_MODEL), compile=False)
head = model.layers[-1]
kernel, bias = head.get_weights()
bias[0::VALUES_PER_SLOT] = -4.0
head.set_weights([kernel, bias])

with tf.GradientTape() as tape:
    pred = model(xb, training=False)
    total_loss = dense_detector_loss(yb, pred)

grad = tape.gradient(total_loss, pred)

batch = tf.reshape(yb, [-1, GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, 5])
output = tf.reshape(pred, [-1, GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, 5])
objectness = batch[..., 0]
logits = output[..., 0]

bce = tf.nn.sigmoid_cross_entropy_with_logits(
    labels=objectness, logits=logits
)

# Reproduce the current hard-negative selection for reporting.
flat_obj = tf.reshape(objectness, [3, -1])
flat_bce = tf.reshape(bce, [3, -1])
n_pos = tf.reduce_sum(flat_obj, axis=1)
n_neg = tf.reduce_sum(1.0 - flat_obj, axis=1)

n_pos_i = tf.cast(n_pos, tf.int32)
n_neg_i = tf.cast(n_neg, tf.int32)
k_pos = tf.minimum(n_neg_i, tf.maximum(1, 3 * n_pos_i))
k_empty = tf.minimum(n_neg_i, tf.constant(100, tf.int32))
k = tf.where(n_pos_i > 0, k_pos, k_empty)

masked = tf.where(flat_obj < 0.5, flat_bce, -tf.ones_like(flat_bce))
sorted_neg = tf.sort(masked, direction="DESCENDING")
ranks = tf.range(tf.shape(sorted_neg)[1])[None, :]
selected = tf.cast(ranks < k[:, None], tf.float32)
selected_neg_loss = tf.maximum(sorted_neg, 0.0) * selected

neg_loss_per_image = (
    tf.reduce_sum(selected_neg_loss, axis=1)
    / tf.maximum(tf.cast(k, tf.float32), 1.0)
)
pos_loss_per_image = (
    tf.reduce_sum(flat_bce * flat_obj, axis=1)
    / tf.maximum(n_pos, 1.0)
)

coord_error = tf.abs(tf.sigmoid(output[..., 1:5]) - batch[..., 1:5])
delta = 0.1
huber = tf.where(
    coord_error <= delta,
    0.5 * tf.square(coord_error),
    delta * (coord_error - 0.5 * delta),
)
coord_mask = objectness[..., None]
box_loss = tf.reduce_sum(huber * coord_mask) / tf.maximum(
    tf.reduce_sum(objectness) * 4.0, 1.0
)

obj_grad = tf.reshape(
    grad[..., 0::VALUES_PER_SLOT],
    [-1, GRID_ROWS, GRID_COLS, SLOTS_PER_CELL],
).numpy()
positive_mask = objectness.numpy() == 1
negative_mask = ~positive_mask
active_negative = negative_mask & (np.abs(obj_grad) > 1e-12)

print("\n=== LOSS COMPONENTS ===")
print("Person boxes per image:", n_pos.numpy().astype(int).tolist())
print("Selected hard negatives per image:", k.numpy().tolist())
print("Positive confidence loss per image:",
      pos_loss_per_image.numpy().tolist())
print("Hard-negative loss per image:",
      neg_loss_per_image.numpy().tolist())
print("Bounding-box loss:", float(box_loss.numpy()))
print("Total loss:", float(total_loss.numpy()))

print("\n=== OBJECTNESS GRADIENTS ===")
print("Mean gradient at positive slots:",
      float(obj_grad[positive_mask].mean()))
print("Mean gradient at active negative slots:",
      float(obj_grad[active_negative].mean())
      if active_negative.any() else "no active negatives")
print("Active negative slots:", int(active_negative.sum()))
print("Total negative slots:", int(negative_mask.sum()))
print("\nDiagnostic only: no weights were updated or saved.")
