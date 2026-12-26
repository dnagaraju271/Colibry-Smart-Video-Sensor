import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tf_keras as keras

import train_mobilenet_npu_deeper_detector_v2 as trainer
from colibry_npu.nnpa_compiler import custom_quantization_tf as colibry_qat

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/mobilenet_npu_deeper_training_v2"
FLOAT_MODEL = RUN / "mobilenet_v1_person_detector.h5"
OUT = RUN / "qat_per_tensor_recovery"
OUT.mkdir(parents=True, exist_ok=True)

EPOCHS = 8
BATCH_SIZE = 8
LEARNING_RATE = 1e-5
PATIENCE = 3
SEED = 57


def main():
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    if not FLOAT_MODEL.is_file():
        raise FileNotFoundError(f"Missing model: {FLOAT_MODEL}")

    print("Loading the existing trained detector...")
    base = keras.models.load_model(str(FLOAT_MODEL), compile=False)
    print("Base model:", base.input_shape, "->", base.output_shape)

    print("\nLoading training data...")
    x_train, y_train, _ = trainer.load_split("train")

    print("Loading held-out validation data...")
    val_images, gt = trainer.evaluator.load_validation_data()
    val_ids = sorted(val_images)
    x_val = np.stack([val_images[k] for k in val_ids]).astype(np.float32)

    val_records = trainer.load_records("val")
    val_targets = {
        image_id: trainer.encode_labels(label_path)
        for image_id, _, label_path in val_records
    }
    missing = [k for k in val_ids if k not in val_targets]
    if missing:
        raise RuntimeError(
            f"{len(missing)} validation image IDs have no training-format labels."
        )

    y_val = np.stack([val_targets[k] for k in val_ids]).astype(np.float32)

    print("Training images:", len(x_train))
    print("Validation images:", len(x_val))
    print("Input shape:", x_train.shape)
    print("Target shape:", y_train.shape)

    print("\nApplying Colibry QAT: 8-bit, per-tensor weights...")
    model = colibry_qat.quantize(
        base,
        activ_nbits=8,
        weight_nbits=8,
        weight_symmetric=False,
        weight_per_axis=False,
    )

    # Keep BatchNormalization layers frozen during fine-tuning.
    for layer in model.layers:
        inner = getattr(layer, "layer", layer)
        if isinstance(inner, keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.legacy.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=trainer.detector_loss,
    )

    best_weights = OUT / "best.weights.h5"
    metrics_path = OUT / "validation_metrics.json"
    history = []

    print("\nEvaluating QAT model before fine-tuning...")
    initial = trainer.evaluate_ap(model, x_val, val_ids, gt)
    best_ap = float(initial["ap50"])
    model.save_weights(str(best_weights))

    print(
        f"Initial QAT AP50={best_ap:.4f}, "
        f"P={initial['precision_at_0_25']:.4f}, "
        f"R={initial['recall_at_0_25']:.4f}"
    )

    best_epoch = 0
    wait = 0

    for epoch in range(1, EPOCHS + 1):
        fit_result = model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            batch_size=BATCH_SIZE,
            epochs=1,
            shuffle=True,
            verbose=2,
        )

        metrics = trainer.evaluate_ap(model, x_val, val_ids, gt)
        ap = float(metrics["ap50"])

        row = {
            "epoch": epoch,
            "train_loss": float(fit_result.history["loss"][-1]),
            "val_loss": float(fit_result.history["val_loss"][-1]),
            **metrics,
        }
        history.append(row)

        print(
            f"QAT epoch {epoch}/{EPOCHS}: "
            f"AP50={ap:.4f}, "
            f"P={metrics['precision_at_0_25']:.4f}, "
            f"R={metrics['recall_at_0_25']:.4f}"
        )

        if ap > best_ap:
            best_ap = ap
            best_epoch = epoch
            wait = 0
            model.save_weights(str(best_weights))
            print("Saved best QAT weights.")
        else:
            wait += 1

        metrics_path.write_text(json.dumps({
            "best_epoch": best_epoch,
            "best_ap50": best_ap,
            "initial_qat_metrics": initial,
            "history": history,
            "weights_file": str(best_weights),
            "note": (
                "The same validation set is used for checkpoint selection. "
                "Final unbiased performance should be measured on a separate test set."
            ),
        }, indent=2))

        if wait >= PATIENCE:
            print("Early stopping: validation AP50 did not improve.")
            break

    model.load_weights(str(best_weights))
    final_metrics = trainer.evaluate_ap(model, x_val, val_ids, gt)

    print("\n===== QAT FINE-TUNING COMPLETE =====")
    print("Best epoch:", best_epoch)
    print("Best AP50:", final_metrics["ap50"])
    print("Precision:", final_metrics["precision_at_0_25"])
    print("Recall:", final_metrics["recall_at_0_25"])
    print("Saved weights:", best_weights)
    print("Metrics:", metrics_path)
    print(
        "This stage produces QAT weights only; "
        "INT8 conversion and Colibry compilation are separate steps."
    )


if __name__ == "__main__":
    main()
