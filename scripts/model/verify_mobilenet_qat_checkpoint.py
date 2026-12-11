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
BASE = RUN / "mobilenet_v1_person_detector.h5"
QAT_DIR = RUN / "qat_per_tensor"
CHECKPOINT = QAT_DIR / "best.weights.h5"
METRICS = QAT_DIR / "validation_metrics.json"

if not CHECKPOINT.is_file():
    raise FileNotFoundError(f"Checkpoint missing: {CHECKPOINT}")

print("Loading original detector and recreating QAT model...")
base = keras.models.load_model(str(BASE), compile=False)

model = colibry_qat.quantize(
    base,
    activ_nbits=8,
    weight_nbits=8,
    weight_symmetric=False,
    weight_per_axis=False,
)

for layer in model.layers:
    inner = getattr(layer, "layer", layer)
    if isinstance(inner, keras.layers.BatchNormalization):
        layer.trainable = False

print("Loading saved checkpoint...")
model.load_weights(str(CHECKPOINT))

print("Loading held-out validation images...")
val_images, gt = trainer.evaluator.load_validation_data()
val_ids = sorted(val_images)
x_val = np.stack([val_images[k] for k in val_ids]).astype(np.float32)

result = trainer.evaluate_ap(model, x_val, val_ids, gt)

print("\n=== CHECKPOINT METRICS ===")
print(json.dumps(result, indent=2))

if METRICS.exists():
    saved = json.loads(METRICS.read_text())
    print("\n=== RECORDED TRAINING RESULTS ===")
    print(json.dumps({
        "best_epoch": saved.get("best_epoch"),
        "best_ap50": saved.get("best_ap50"),
    }, indent=2))

print("\nVerification complete. No model files were changed.")
