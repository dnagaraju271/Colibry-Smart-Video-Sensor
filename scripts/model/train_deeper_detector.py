from pathlib import Path

import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_dense_detector import dense_detector_loss, load_split
from grid_target_utils import (
    GRID_ROWS,
    GRID_COLS,
    SLOTS_PER_CELL,
    VALUES_PER_SLOT,
)

ROOT = Path(__file__).resolve().parents[2]

INITIAL_MODEL = (
    ROOT / "tests/compiler_smoke/deeper_detector_baseline"
    / "deeper_person_detector.h5"
)
RUN_DIR = ROOT / "runs/deeper_detector_training"

EPOCHS = 30
BATCH_SIZE = 8
LEARNING_RATE = 1e-3


def main():
    np.random.seed(42)
    tf.random.set_seed(42)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    if not INITIAL_MODEL.exists():
        raise FileNotFoundError(
            f"Deeper model not found: {INITIAL_MODEL}"
        )

    print("Loading training data...")
    x_train, y_train = load_split("train")

    print("\nLoading validation data...")
    x_val, y_val = load_split("val")

    model = keras.models.load_model(
        str(INITIAL_MODEL),
        compile=False,
    )

    expected_output = (
        None,
        GRID_ROWS,
        GRID_COLS,
        SLOTS_PER_CELL * VALUES_PER_SLOT,
    )

    print("\nModel input:", model.input_shape)
    print("Model output:", model.output_shape)
    print("Parameters:", model.count_params())

    if model.output_shape != expected_output:
        raise ValueError(
            f"Expected output {expected_output}; "
            f"received {model.output_shape}"
        )

    # Initialize objectness logits to favor low initial confidence.
    final_layer = model.layers[-1]
    weights = final_layer.get_weights()

    if len(weights) != 2:
        raise ValueError(
            "Expected the final prediction layer to have kernel and bias."
        )

    kernel, bias = weights
    bias[0::VALUES_PER_SLOT] = -4.0
    final_layer.set_weights([kernel, bias])

    model.compile(
        optimizer=keras.optimizers.legacy.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=dense_detector_loss,
    )

    best_weights = RUN_DIR / "best.weights.h5"
    history_csv = RUN_DIR / "history.csv"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(history_csv)),
    ]

    print("\nStarting deeper-model training...")
    print("Maximum epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)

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

    # Explicitly reload the best validation-loss checkpoint.
    if not best_weights.exists():
        raise RuntimeError("No best-weights checkpoint was created.")

    model.load_weights(str(best_weights))

    export_path = (
        RUN_DIR / "dense_person_grid_detector_trained.h5"
    )
    model.save(str(export_path), include_optimizer=False)

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    print("\n=== DEEPER MODEL TRAINING COMPLETE ===")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", float(min(history.history["val_loss"])))
    print("Training history:", history_csv)
    print("Best weights:", best_weights)
    print("Exported model:", export_path)
    print(
        "\nValidation loss is not detection mAP. "
        "Next, evaluate person-detection precision, recall and AP."
    )


if __name__ == "__main__":
    main()
