from pathlib import Path
import numpy as np
import tf_keras as keras
from tf_keras import layers

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/mobilenet_npu_deeper"
OUT.mkdir(parents=True, exist_ok=True)

H, W = 128, 160
ALPHA = 0.25

print("Loading pretrained MobileNetV1 weights...")
source = keras.applications.MobileNet(
    input_shape=(H, W, 3),
    alpha=ALPHA,
    include_top=False,
    weights="imagenet",
)

print("Building a backbone without ZeroPadding2D...")
inputs = keras.Input(shape=(H, W, 1), name="grayscale_input")

x = layers.Conv2D(
    8, 3, strides=2, padding="same", use_bias=False, name="conv1"
)(inputs)
x = layers.BatchNormalization(name="conv1_bn")(x)
x = layers.ReLU(name="conv1_relu")(x)

# Block configuration matches MobileNetV1 alpha=0.25 through block 5.
# Strided depthwise layers use SAME padding instead of explicit padding ops.
blocks = [
    (1, 8, 1, 16),
    (2, 16, 2, 32),
    (3, 32, 1, 32),
    (4, 32, 2, 64),
    (5, 64, 1, 64),
    (6, 64, 2, 128),
    (7, 128, 1, 128),
]

for block, channels, stride, pointwise_channels in blocks:
    x = layers.DepthwiseConv2D(
        3,
        strides=stride,
        padding="same",
        use_bias=False,
        name=f"conv_dw_{block}",
    )(x)
    x = layers.BatchNormalization(name=f"conv_dw_{block}_bn")(x)
    x = layers.ReLU(name=f"conv_dw_{block}_relu")(x)

    x = layers.Conv2D(
        pointwise_channels,
        1,
        padding="same",
        use_bias=False,
        name=f"conv_pw_{block}",
    )(x)
    x = layers.BatchNormalization(name=f"conv_pw_{block}_bn")(x)
    x = layers.ReLU(name=f"conv_pw_{block}_relu")(x)

outputs = layers.Conv2D(
    5, 1, padding="same", activation="linear", name="grid_predictions"
)(x)

model = keras.Model(inputs, outputs, name="mobilenet_v1_person_detector")

print("Transferring pretrained weights...")
rgb_kernel = source.get_layer("conv1").get_weights()[0]
model.get_layer("conv1").set_weights([
    2.0 * np.sum(rgb_kernel, axis=2, keepdims=True)
])

# Account for MobileNet's standard [-1, 1] input preprocessing
# while this model accepts grayscale pixels normalized to [0, 1].
gamma, beta, mean, variance = source.get_layer("conv1_bn").get_weights()
mean_shift = np.sum(rgb_kernel, axis=(0, 1, 2))
model.get_layer("conv1_bn").set_weights([
    gamma, beta, mean + mean_shift, variance
])

for target_layer in model.layers:
    name = target_layer.name
    if name in {"conv1", "conv1_bn", "grid_predictions"}:
        continue

    target_weights = target_layer.get_weights()
    if not target_weights:
        continue

    source_weights = source.get_layer(name).get_weights()
    if [w.shape for w in target_weights] != [w.shape for w in source_weights]:
        raise RuntimeError(f"Weight shape mismatch in layer {name}")

    target_layer.set_weights(source_weights)

kernel, bias = model.get_layer("grid_predictions").get_weights()
bias[0] = -3.0
model.get_layer("grid_predictions").set_weights([kernel, bias])

if tuple(model.output_shape) != (None, 8, 10, 5):
    raise RuntimeError(f"Unexpected output shape: {model.output_shape}")

unsupported = [
    layer.name for layer in model.layers
    if isinstance(layer, layers.ZeroPadding2D)
]
if unsupported:
    raise RuntimeError(f"Explicit padding still present: {unsupported}")

model_path = OUT / "mobilenet_v1_stride16.h5"
model.save(str(model_path), include_optimizer=False)

test_x = np.random.default_rng(42).random(
    (1, H, W, 1), dtype=np.float32
)
test_y = model.predict(test_x, verbose=0)

print("\nModel input:", model.input_shape)
print("Model output:", model.output_shape)
print("Parameters:", model.count_params())
print("Explicit ZeroPadding2D layers:", len(unsupported))
print("Forward pass finite:", bool(np.isfinite(test_y).all()))
print("Saved model:", model_path)
