from pathlib import Path

import numpy as np
import tf_keras as keras

from tf_keras import layers

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/compiler_smoke/deeper_detector_baseline"
OUT.mkdir(parents=True, exist_ok=True)

bias = keras.initializers.Constant(0.01)

inputs = keras.Input(
    shape=(128, 160, 1),
    name="grayscale_input",
)

# Initial spatial feature extraction.
x = layers.Conv2D(
    8, 3, strides=2, padding="same",
    activation="relu", use_bias=True,
    bias_initializer=bias, name="stem_conv",
)(inputs)

# Downsample to a 32 x 40 feature map.
x = layers.DepthwiseConv2D(
    3, strides=2, padding="same",
    depth_multiplier=1, activation="relu",
    use_bias=True, bias_initializer=bias,
    name="downsample_depthwise",
)(x)

# Increase feature channels and mix spatial features.
x = layers.Conv2D(
    24, 1, padding="same",
    activation="relu", use_bias=True,
    bias_initializer=bias, name="pointwise_1",
)(x)

# Add depth while preserving the 32 x 40 grid.
for block in range(1, 7):
    x = layers.DepthwiseConv2D(
        3, strides=1, padding="same",
        depth_multiplier=1, activation="relu",
        use_bias=True, bias_initializer=bias,
        name=f"depthwise_{block}",
    )(x)

    x = layers.Conv2D(
        24, 1, padding="same",
        activation="relu", use_bias=True,
        bias_initializer=bias, name=f"pointwise_{block + 1}",
    )(x)

# Four prediction slots, each with five raw values.
outputs = layers.Conv2D(
    20, 1, padding="same",
    activation="linear", use_bias=True,
    bias_initializer=bias, name="grid_predictions",
)(x)

model = keras.Model(inputs, outputs, name="deeper_person_detector")

model_path = OUT / "deeper_person_detector.h5"
model.save(str(model_path), include_optimizer=False)

# Confirm the dimensions with a real forward pass.
sample = np.zeros((1, 128, 160, 1), dtype=np.float32)
prediction = model(sample, training=False)

print("Saved model:", model_path)
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Parameter count:", model.count_params())
print("Forward-pass output shape:", prediction.shape)
print("Architecture creation: PASSED")
