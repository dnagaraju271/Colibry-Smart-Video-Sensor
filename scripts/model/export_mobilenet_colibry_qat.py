import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from pathlib import Path
import numpy as np
import tensorflow as tf
import tf_keras as keras

from colibry_npu.nnpa_compiler import custom_quantization_tf as colibry_qat

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/mobilenet_npu_deeper_training_v2"

BASE_MODEL = RUN / "mobilenet_v1_person_detector.h5"
CHECKPOINT = RUN / "qat_per_tensor_recovery/best.weights.h5"
OUTPUT_DIR = RUN / "qat_per_tensor_recovery"
OUTPUT_MODEL = OUTPUT_DIR / "mobilenet_v1_person_detector_qat.h5"

for path in (BASE_MODEL, CHECKPOINT):
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")

print("Loading original detector...")
base = keras.models.load_model(str(BASE_MODEL), compile=False)

print("Rebuilding Colibry QAT model...")
model = colibry_qat.quantize(
    base,
    activ_nbits=8,
    weight_nbits=8,
    weight_symmetric=False,
    weight_per_axis=False,
)

# Match the training setup before restoring its best checkpoint.
for layer in model.layers:
    inner = getattr(layer, "layer", layer)
    if isinstance(inner, keras.layers.BatchNormalization):
        layer.trainable = False

print("Restoring recovered best checkpoint...")
model.load_weights(str(CHECKPOINT))

print("Saving complete QAT model...")
model.save(str(OUTPUT_MODEL), include_optimizer=False)

# Test that the saved model can be loaded again with Colibry's QAT classes.
custom_objects = {
    "DenseQuantizeConfig": colibry_qat.DenseQuantizeConfig,
    "ConvQuantizeConfig": colibry_qat.ConvQuantizeConfig,
    "OutputQuantizeConfig": colibry_qat.OutputQuantizeConfig,
    "NoOpQuantizeConfig": colibry_qat.NoOpQuantizeConfig,
}

with colibry_qat.quantize_scope(custom_objects):
    restored = keras.models.load_model(
        str(OUTPUT_MODEL),
        compile=False,
    )

test_input = np.zeros((1, 128, 160, 1), dtype=np.float32)
test_output = restored(test_input, training=False)

print("\n=== QAT EXPORT CHECK ===")
print("Saved model:", OUTPUT_MODEL)
print("File size:", OUTPUT_MODEL.stat().st_size, "bytes")
print("Input shape:", restored.input_shape)
print("Output shape:", tuple(test_output.shape))
print("Output finite:", bool(tf.reduce_all(tf.math.is_finite(test_output))))

if tuple(test_output.shape) != (1, 8, 10, 5):
    raise RuntimeError("Unexpected detector output shape.")

if not bool(tf.reduce_all(tf.math.is_finite(test_output))):
    raise RuntimeError("Model returned non-finite output values.")

print("QAT export and reload checks passed.")
