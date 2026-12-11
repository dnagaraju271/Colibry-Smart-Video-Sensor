from pathlib import Path

import json
import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras import layers

from train_dense_detector import load_split
from grid_target_utils import (
    GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
)

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "runs/single_slot_detector_training"

EPOCHS = 40
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
POSITIVE_ALPHA = 0.75
NEGATIVE_ALPHA = 0.25


def to_single_slot(targets):
    """Keep slot 0 from the existing four-slot encoded targets."""
    shaped = targets.reshape(
        -1, GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
    )
    return shaped[..., 0, :].astype(np.float32)


def single_slot_loss(y_true, y_pred):
    true_obj = y_true[..., 0]
    logits = y_pred[..., 0]
    probabilities = tf.sigmoid(logits)

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=true_obj,
        logits=logits,
    )

    p_t = (
        true_obj * probabilities
        + (1.0 - true_obj) * (1.0 - probabilities)
    )

    alpha_t = (
        true_obj * POSITIVE_ALPHA
        + (1.0 - true_obj) * NEGATIVE_ALPHA
    )
    focal = alpha_t * tf.square(1.0 - p_t) * bce

    positive_count = tf.reduce_sum(true_obj, axis=[1, 2])
    per_image_obj_loss = (
        tf.reduce_sum(focal, axis=[1, 2])
        / tf.maximum(positive_count, 1.0)
    )
    objectness_loss = tf.reduce_mean(per_image_obj_loss)

    pred_coords = tf.sigmoid(y_pred[..., 1:5])
    true_coords = y_true[..., 1:5]
    error = tf.abs(pred_coords - true_coords)

    delta = 0.1
    huber = tf.where(
        error <= delta,
        0.5 * tf.square(error),
        delta * (error - 0.5 * delta),
    )

    positive_mask = true_obj[..., None]
    coordinate_count = tf.maximum(
        tf.reduce_sum(true_obj) * 4.0, 1.0
    )
    box_loss = tf.reduce_sum(huber * positive_mask) / coordinate_count

    return objectness_loss + 5.0 * box_loss


def build_model():
    bias = keras.initializers.Constant(0.01)

    inputs = keras.Input(shape=(128, 160, 1), name="grayscale_input")

    x = layers.Conv2D(
        8, 3, strides=2, padding="same",
        activation="relu", use_bias=True,
        bias_initializer=bias, name="stem_conv",
    )(inputs)

    x = layers.DepthwiseConv2D(
        3, strides=2, padding="same",
        activation="relu", use_bias=True,
        bias_initializer=bias, name="downsample_depthwise",
    )(x)

    x = layers.Conv2D(
        24, 1, padding="same",
        activation="relu", use_bias=True,
        bias_initializer=bias, name="pointwise_1",
    )(x)

    for block in range(1, 7):
        x = layers.DepthwiseConv2D(
            3, padding="same", activation="relu",
            use_bias=True, bias_initializer=bias,
            name=f"depthwise_{block}",
        )(x)

        x = layers.Conv2D(
            24, 1, padding="same", activation="relu",
            use_bias=True, bias_initializer=bias,
            name=f"pointwise_{block + 1}",
        )(x)

    outputs = layers.Conv2D(
        5, 1, padding="same", activation="linear",
        use_bias=True, bias_initializer=bias,
        name="grid_predictions",
    )(x)

    model = keras.Model(inputs, outputs, name="single_slot_person_detector")

    # Initialize the sole objectness logit in each cell to a low confidence.
    kernel, output_bias = model.layers[-1].get_weights()
    output_bias[0] = -4.0
    model.layers[-1].set_weights([kernel, output_bias])

    return model


def main():
    np.random.seed(42)
    tf.random.set_seed(42)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading original encoded dataset...")
    x_train, y_train_original = load_split("train")
    x_val, y_val_original = load_split("val")

    source_train_boxes = int(
        y_train_original[..., 0::VALUES_PER_SLOT].sum()
    )
    source_val_boxes = int(
        y_val_original[..., 0::VALUES_PER_SLOT].sum()
    )

    y_train = to_single_slot(y_train_original)
    y_val = to_single_slot(y_val_original)

    kept_train = int(y_train[..., 0].sum())
    kept_val = int(y_val[..., 0].sum())

    print("\n=== SINGLE-SLOT DATASET ===")
    print("Training images:", len(x_train))
    print("Validation images:", len(x_val))
    print("Training boxes retained:", kept_train, "/", source_train_boxes)
    print("Training boxes dropped by cell collisions:",
          source_train_boxes - kept_train)
    print("Validation boxes retained:", kept_val, "/", source_val_boxes)
    print("Validation boxes dropped by cell collisions:",
          source_val_boxes - kept_val)
    print("Training target shape:", y_train.shape)
    print("Validation target shape:", y_val.shape)

    model = build_model()

    expected_output = (None, GRID_ROWS, GRID_COLS, VALUES_PER_SLOT)
    if model.output_shape != expected_output:
        raise ValueError(
            f"Expected output {expected_output}; got {model.output_shape}"
        )

    print("\nModel input:", model.input_shape)
    print("Model output:", model.output_shape)
    print("Parameters:", model.count_params())
    print("Positive focal alpha:", POSITIVE_ALPHA)
    print("Negative focal alpha:", NEGATIVE_ALPHA)

    model.compile(
        optimizer=keras.optimizers.legacy.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=single_slot_loss,
    )

    best_weights = RUN_DIR / "best.weights.h5"
    history_csv = RUN_DIR / "history.csv"
    export_path = RUN_DIR / "single_slot_person_detector_trained.h5"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(history_csv)),
    ]

    print("\nStarting single-slot training...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    if not best_weights.exists():
        raise RuntimeError("Best validation checkpoint was not created.")

    model.load_weights(str(best_weights))
    model.save(str(export_path), include_optimizer=False)

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    result = {
        "best_epoch": best_epoch,
        "best_validation_loss": float(min(history.history["val_loss"])),
        "training_boxes_retained": kept_train,
        "validation_boxes_retained": kept_val,
        "training_boxes_dropped": source_train_boxes - kept_train,
        "validation_boxes_dropped": source_val_boxes - kept_val,
        "positive_alpha": POSITIVE_ALPHA,
        "negative_alpha": NEGATIVE_ALPHA,
        "parameters": int(model.count_params()),
        "model_path": str(export_path),
    }
    (RUN_DIR / "training_summary.json").write_text(
        json.dumps(result, indent=2)
    )

    print("\n=== SINGLE-SLOT TRAINING COMPLETE ===")
    for key, value in result.items():
        print(f"{key}: {value}")
    print("Training history:", history_csv)
    print("Best weights:", best_weights)


if __name__ == "__main__":
    main()
