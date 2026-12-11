import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_dense_detector import (
    INITIAL_MODEL,
    VALUES_PER_SLOT,
    dense_detector_loss,
    load_split,
)

ROOT = INITIAL_MODEL.parents[2] if False else None

x, y = load_split("train")

# Select two images containing people and one empty image.
box_counts = y[..., 0::VALUES_PER_SLOT].sum(axis=(1, 2, 3))
positive_ids = np.where(box_counts > 0)[0]
empty_ids = np.where(box_counts == 0)[0]

if len(positive_ids) < 2 or len(empty_ids) < 1:
    raise RuntimeError("Not enough images for the gradient test.")

indices = np.array([positive_ids[0], positive_ids[1], empty_ids[0]])
xb = tf.convert_to_tensor(x[indices], dtype=tf.float32)
yb = tf.convert_to_tensor(y[indices], dtype=tf.float32)

model = keras.models.load_model(str(INITIAL_MODEL), compile=False)

# Match the confidence initialization used by training.
head = model.layers[-1]
kernel, bias = head.get_weights()
bias[0::VALUES_PER_SLOT] = -4.0
head.set_weights([kernel, bias])

def confidence_summary(prediction, targets):
    p = prediction.numpy().reshape(-1, 32, 40, 4, 5)
    t = targets.numpy().reshape(-1, 32, 40, 4, 5)

    scores = 1.0 / (
        1.0 + np.exp(-np.clip(p[..., 0], -50, 50))
    )
    positive = t[..., 0] == 1
    negative = ~positive

    print("  Person-slot mean confidence:",
          float(scores[positive].mean()))
    print("  Empty-slot mean confidence:",
          float(scores[negative].mean()))

print("Selected person boxes:", int(box_counts[indices].sum()))
print("Selected images:", len(indices))

before = model(xb, training=False)
print("\nBefore update:")
confidence_summary(before, yb)

with tf.GradientTape() as tape:
    prediction = model(xb, training=True)
    loss = dense_detector_loss(yb, prediction)

gradients = tape.gradient(loss, model.trainable_variables)
valid_grads = [
    g for g in gradients
    if g is not None
]

if not valid_grads:
    raise RuntimeError("No gradients reached trainable variables.")

gradient_norm = tf.linalg.global_norm(valid_grads).numpy()
all_finite = all(
    bool(tf.reduce_all(tf.math.is_finite(g)).numpy())
    for g in valid_grads
)
print("\nTraining loss:", float(loss.numpy()))
print("Global gradient norm:", float(gradient_norm))
print("All gradients finite:", all_finite)

head_bias_gradient = None
for variable, gradient in zip(model.trainable_variables, gradients):
    if gradient is not None and variable is head.bias:
        head_bias_gradient = gradient.numpy()
        break

if head_bias_gradient is None:
    print("Could not locate final-layer bias gradient by variable identity.")
else:
    obj_grad = head_bias_gradient[0::VALUES_PER_SLOT]
    print("Final-layer objectness-bias gradient mean abs:",
          float(np.mean(np.abs(obj_grad))))
    print("Final-layer objectness-bias gradient min/max:",
          float(obj_grad.min()), float(obj_grad.max()))

if not all_finite or gradient_norm == 0.0:
    raise RuntimeError("Gradient check failed.")

optimizer = keras.optimizers.legacy.Adam(learning_rate=1e-3)
optimizer.apply_gradients(zip(gradients, model.trainable_variables))

after = model(xb, training=False)
print("\nAfter one optimizer update:")
confidence_summary(after, yb)

delta = float(
    tf.reduce_mean(tf.abs(after - before)).numpy()
)
print("Mean absolute output change:", delta)

if delta == 0.0:
    raise RuntimeError("The model outputs did not change after update.")

print("\nPASS: gradients are finite, nonzero, and update the model.")
print("The original model files were not modified.")
