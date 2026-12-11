import os

# Select legacy Keras before importing TensorFlow.
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from pathlib import Path
import tensorflow as tf
import tf_keras as keras
from colibry_npu.nnpa_compiler import custom_quantization_tf as colibry_qat

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    ROOT
    / "runs/mobilenet_npu_deeper_training_v2/"
      "mobilenet_v1_person_detector.h5"
)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Trained detector not found: {MODEL_PATH}")

print("TensorFlow:", tf.__version__)
print("Loading existing trained detector...")
model = keras.models.load_model(str(MODEL_PATH), compile=False)

print("Original input shape:", model.input_shape)
print("Original output shape:", model.output_shape)
print("Original parameters:", model.count_params())

print("\nApplying Colibry QAT transformation...")
qat_model = colibry_qat.quantize(
    model,
    activ_nbits=8,
    weight_nbits=8,
    weight_symmetric=False,
    weight_per_axis=False,
)

print("\nQAT transformation completed.")
print("QAT input shape:", qat_model.input_shape)
print("QAT output shape:", qat_model.output_shape)

dummy = tf.zeros((1, 128, 160, 1), dtype=tf.float32)
output = qat_model(dummy, training=False)

print("Test output shape:", tuple(output.shape))
print("Test output finite:", bool(tf.reduce_all(tf.math.is_finite(output))))
print("Compatibility test passed; no model was saved or overwritten.")
