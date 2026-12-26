import tf_keras as keras
from tf_keras import layers


def build_model():
    """Moderately wider detector; output remains (32, 40, 5)."""
    bias = keras.initializers.Constant(0.01)
    inputs = keras.Input(shape=(128, 160, 1), name="grayscale_input")

    x = layers.Conv2D(
        16, 3, strides=2, padding="same", activation="relu",
        use_bias=True, bias_initializer=bias, name="stem_conv",
    )(inputs)
    x = layers.DepthwiseConv2D(
        3, strides=2, padding="same", activation="relu",
        use_bias=True, bias_initializer=bias, name="downsample_depthwise",
    )(x)
    x = layers.Conv2D(
        48, 1, padding="same", activation="relu",
        use_bias=True, bias_initializer=bias, name="pointwise_stem",
    )(x)

    # Keep spatial resolution at 32x40 while increasing feature capacity.
    for block in range(1, 7):
        x = layers.DepthwiseConv2D(
            3, padding="same", activation="relu", use_bias=True,
            bias_initializer=bias, name=f"depthwise_{block}",
        )(x)
        x = layers.Conv2D(
            48, 1, padding="same", activation="relu", use_bias=True,
            bias_initializer=bias, name=f"pointwise_{block}",
        )(x)

    outputs = layers.Conv2D(
        5, 1, padding="same", activation="linear", use_bias=True,
        bias_initializer=bias, name="grid_predictions",
    )(x)
    model = keras.Model(inputs, outputs, name="wider_person_detector")

    # Initialize objectness low, as in the existing baseline architecture.
    kernel, output_bias = model.layers[-1].get_weights()
    output_bias[0] = -4.0
    model.layers[-1].set_weights([kernel, output_bias])
    return model
