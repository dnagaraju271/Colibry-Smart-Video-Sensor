from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]

float_path = ROOT / "runs/mobilenet_npu_deeper_training_v2/mobilenet_v1_person_detector.h5"
int8_path = ROOT / "runs/mobilenet_npu_deeper_training_v2/quantized_recalibrated/mobilenet_v1_person_detector_int8_calibrated.tflite"
calib_path = ROOT / "runs/mobilenet_npu_deeper_training_v2/calibration_balanced.npz"

# Load calibration images
data = np.load(calib_path)
print("Calibration arrays:", {
    name: data[name].shape for name in data.files
})
x = data["x_test"].astype(np.float32)[:100]

print("Input shape:", x.shape)
print("Input range:", float(x.min()), "to", float(x.max()))

# Float model outputs
class CompatibleDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config.pop("groups", None)
        return cls(**config)

model = tf.keras.models.load_model(
    float_path,
    compile=False,
    custom_objects={
        "DepthwiseConv2D": CompatibleDepthwiseConv2D
    }
)
float_outputs = model.predict(x, verbose=0)

# INT8 TFLite outputs
interpreter = tf.lite.Interpreter(model_path=str(int8_path))
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

in_scale, in_zero = inp["quantization"]
out_scale, out_zero = out["quantization"]

int8_outputs = []

for image in x:
    qx = np.rint(image / in_scale + in_zero)
    qx = np.clip(
        qx,
        np.iinfo(inp["dtype"]).min,
        np.iinfo(inp["dtype"]).max
    ).astype(inp["dtype"])

    interpreter.set_tensor(inp["index"], qx[None, ...])
    interpreter.invoke()

    qy = interpreter.get_tensor(out["index"]).astype(np.float32)
    y = (qy - out_zero) * out_scale
    int8_outputs.append(y[0])

int8_outputs = np.asarray(int8_outputs)

print("\nFloat output shape:", float_outputs.shape)
print("INT8 output shape:", int8_outputs.shape)
print("INT8 output scale:", out_scale, "zero point:", out_zero)

# Compare raw values channel by channel, before box decoding
print("\n=== RAW OUTPUT COMPARISON ===")
for c in range(float_outputs.shape[-1]):
    a = float_outputs[..., c].ravel()
    b = int8_outputs[..., c].ravel()

    corr = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else float("nan")
    print(
        f"Channel {c}: "
        f"float_range=({a.min():.4f}, {a.max():.4f}), "
        f"int8_range=({b.min():.4f}, {b.max():.4f}), "
        f"MAE={np.mean(np.abs(a-b)):.5f}, "
        f"correlation={corr:.4f}"
    )

# Check whether the quantized output is hitting INT8 limits
raw_min = np.iinfo(out["dtype"]).min
raw_max = np.iinfo(out["dtype"]).max
print("\n=== INT8 SATURATION ===")
print("Raw output at minimum code:", np.mean(qy == raw_min))
print("Raw output at maximum code:", np.mean(qy == raw_max))
