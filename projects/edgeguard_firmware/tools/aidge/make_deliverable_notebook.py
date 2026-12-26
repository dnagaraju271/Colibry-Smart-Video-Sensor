"""Builds deliverable/ISEP-ISEP-ASYGN/EdgeGuard_Aidge.ipynb from the cells below."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# EdgeGuard: person counting on the ColibryNPU with Aidge

**ASYGN Aidge challenge, Smart Video Sensor, team ISEP-ISEP-ASYGN.**

EdgeGuard counts the people who cross a virtual line in front of a Colibry Tiny Evalboard. The camera gives
160×120 grayscale frames. A small convolutional detector runs on the NNPA and finds the people. The RISC-V
tracks them and counts each line crossing. The counts go to a Mac over Bluetooth Low Energy.

This notebook reproduces the model side of that pipeline, from the trained network to the file that is
flashed on the board:

| Step | What happens | Tool |
|---|---|---|
| 1 | Load the board validation set and the calibration images | numpy, Pillow |
| 2 | Load the trained float32 detector | Keras (tf_keras) |
| 3 | Convert it to ONNX, operator by operator | onnx |
| 4 | Import the ONNX graph into Aidge and check it against Keras | `aidge_onnx`, `aidge_backend_cpu` |
| 5 | Post-training quantization to int8 | `aidge_quantization.quantize_network` |
| 6 | F1 score on the board validation set, float32 vs int8 | Aidge CPU backend |
| 7 | Export to the ColibryNPU bitstream (`.nnpa`) | `aidge_export_colibry` |
| 8 | Memory, parameters, activations, cycles, energy | the export's compiler report + this notebook |

It runs top to bottom on a CPU in about 2–4 minutes and needs no board. Everything it writes goes to `outputs/`.
The training itself ran in Keras beforehand (see the README: Aidge 0.10 has no loss for this detector's
training objective). Every step after training happens in Aidge.
""")

code(r"""
import contextlib, hashlib, io, json, os, re, sys, time, warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"               # quiet TensorFlow start-up (set before importing it)
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path.cwd()
DATA = ROOT / "data"
MODEL_KERAS = ROOT / "model" / "edgeguard_aidge_v2.keras"
SHIPPED_NNPA = ROOT / "firmware" / "bin" / "edgeguard_aidge_v2_official_int8.nnpa"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
assert MODEL_KERAS.exists(), "run the notebook from the deliverable folder (next to model/ and data/)"

IMAGE_W, IMAGE_H = 160, 120          # camera frame (QQVGA, grayscale)
GRID_W, GRID_H = 40, 30              # detector output grid: one cell per 4x4 pixels
MIN_POS_H = 16                       # people smaller than 16 px are not required (same rule as in training)
NNPA_CLOCK_HZ = 40e6                 # NNPA clock in the firmware
t_start = time.time()
""")

md(r"""
## 1. Data

The full training set (5,398 images: COCO people resized to 160×120 grayscale, plus frames recorded with the
board's own camera) is too big for this folder. Two subsets are included, and they are all this notebook needs:

- `data/board_val/`: the **160 board-camera validation frames** (87 with a person, 73 empty, 88 boxes). They were
  recorded with the Evalboard in the rooms where the counter runs. They were held out from training in 30 s
  chunks with a 2 s guard, so near-duplicate frames of the training set are excluded. Labels use the YOLO
  format: `class cx cy w h`, normalised to [0, 1].
- `data/calib/`: the **64 training images** used to calibrate the int8 quantization. These are the same 64
  images the shipped `.nnpa` was calibrated with (fixed random draw, seed 0), so the export below reproduces it.
""")

code(r"""
def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), np.uint8)

def load_labels(path):
    rows = [l.split() for l in Path(path).read_text().splitlines() if l.strip()]
    return np.asarray([[float(v) for v in r[1:5]] for r in rows], np.float32).reshape(-1, 4)

val_files = sorted((DATA / "board_val" / "images").glob("*.png"))
val_imgs = np.stack([load_gray(f) for f in val_files])
val_gts = [load_labels(DATA / "board_val" / "labels" / (f.stem + ".txt")) for f in val_files]
calib_files = sorted((DATA / "calib").glob("*.png"))
calib_imgs = np.stack([load_gray(f) for f in calib_files])

print(f"board validation: {len(val_files)} frames {val_imgs.shape[1:]}, "
      f"{sum(len(g) > 0 for g in val_gts)} with a person, {sum(len(g) == 0 for g in val_gts)} empty, "
      f"{sum(len(g) for g in val_gts)} boxes")
print(f"calibration:      {len(calib_files)} images")

def draw_boxes(ax, img, boxes, color="lime", scores=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255); ax.axis("off")
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        ax.add_patch(plt.Rectangle((x0 * IMAGE_W, y0 * IMAGE_H), (x1 - x0) * IMAGE_W, (y1 - y0) * IMAGE_H,
                                   fill=False, color=color, lw=1.5))
        if scores is not None:
            ax.text(x0 * IMAGE_W, y0 * IMAGE_H - 2, f"{scores[i]:.2f}", color=color, fontsize=7)

def cxcywh_to_xyxy(b):
    return [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h in b]

show = [i for i, g in enumerate(val_gts) if len(g)][:4] + [i for i, g in enumerate(val_gts) if not len(g)][:2]
fig, axs = plt.subplots(1, len(show), figsize=(3 * len(show), 2.3))
for ax, i in zip(axs, show):
    draw_boxes(ax, val_imgs[i], cxcywh_to_xyxy(val_gts[i]))
fig.suptitle("Board validation frames with their labels"); plt.tight_layout(); plt.show()
""")

md(r"""
## 2. The trained Keras detector

The detector was designed for the NNPA from the start. It uses only operators the ColibryNPU compiler supports:
Conv, depthwise Conv, ReLU and Add.

- **Stem:** Conv 3×3 stride 2 (16 channels), depthwise 3×3 stride 2, Conv 1×1 to 32 channels. This brings
  160×120 down to the 40×30 grid.
- **Body:** 8 residual blocks [depthwise 5×5 → Conv 1×1 → Add → ReLU]. The 5×5 kernels give a receptive field
  of about 135 px, so the cell that predicts a person sees the whole person, even someone standing close.
- **Head:** Conv 1×1 to 5 channels per cell: objectness, x/y offset in the cell, width, height (logits).

The input is `pixel / 255`. The model was trained in Keras (augmentation with dark, blurred, noisy, shifted
and flipped frames; per-image BCE with hard negatives, GIoU and Huber box losses). The file below is the epoch
with the best F1 on the board validation frames.
""")

code(r"""
@contextlib.contextmanager
def quiet_native_stderr():
    # TensorFlow's C++ start-up messages (absl, cuDNN/cuBLAS registration) ignore
    # TF_CPP_MIN_LOG_LEVEL: send the process's stderr to /dev/null while importing.
    sys.stderr.flush()
    saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2); os.close(saved); os.close(null)

with quiet_native_stderr():
    import tensorflow as tf
    import tf_keras as keras
tf.get_logger().setLevel("ERROR")

def build_edgeguard_model(stem=16, features=32, blocks=8, kernel=5):
    inputs = keras.Input(shape=(IMAGE_H, IMAGE_W, 1), name="grayscale_input")
    x = keras.layers.Conv2D(stem, 3, strides=2, padding="same", activation="relu", name="stem_conv")(inputs)
    x = keras.layers.DepthwiseConv2D(3, strides=2, padding="same", activation="relu", name="downsample_dw")(x)
    x = keras.layers.Conv2D(features, 1, padding="same", activation="relu", name="expand_pw")(x)
    for b in range(1, blocks + 1):
        y = keras.layers.DepthwiseConv2D(kernel, padding="same", activation="relu", name=f"dw_{b}")(x)
        y = keras.layers.Conv2D(features, 1, padding="same", activation="linear", name=f"pw_{b}")(y)
        x = keras.layers.Add(name=f"add_{b}")([x, y])
        x = keras.layers.ReLU(name=f"relu_{b}")(x)
    out = keras.layers.Conv2D(5, 1, padding="same", activation="linear", name="grid_predictions")(x)
    return keras.Model(inputs, out, name="edgeguard_detector")

kmodel = build_edgeguard_model()
kmodel.load_weights(str(MODEL_KERAS))          # weights of the .keras file (Keras 3 format)
n_params = kmodel.count_params()
n_bias = sum(l.get_weights()[1].size for l in kmodel.layers if l.get_weights())
print(f"{len(kmodel.layers)} layers, {n_params:,} parameters ({n_params - n_bias:,} weights + {n_bias} biases)")
print("output:", kmodel.output_shape, "= 30x40 grid, 5 values per cell")

keras_out = kmodel.predict(val_imgs[..., None].astype(np.float32) / 255.0, batch_size=32, verbose=0)
print("Keras float32 output on the validation set:", keras_out.shape)
""")

md(r"""
## 3. Keras → ONNX

Aidge imports ONNX. The graph is written operator by operator from the Keras layers, so the file contains
nothing but the operators the NNPA supports:

- Weights go from Keras layout (kh, kw, Cin, Cout) to ONNX (Cout, Cin, kh, kw).
- A depthwise convolution becomes a Conv with `group = channels`.
- TensorFlow's "same" padding with stride 2 pads only at the bottom/right. It becomes explicit ONNX pads.
- The last Conv writes the graph output directly: the Colibry export has no kernel for an Identity node.
""")

code(r"""
import onnx
from onnx import TensorProto, helper, numpy_helper

def same_pads(size, k, s):
    out = -(-size // s)
    total = max((out - 1) * s + k - size, 0)
    return total // 2, total - total // 2, out

def keras_to_onnx(model, path):
    nodes, inits = [], []
    h, w, c, x = IMAGE_H, IMAGE_W, 1, "input"
    def conv(name, x, h, w, c, last=False):
        layer = model.get_layer(name)
        kern, bias = layer.get_weights()
        cfg = layer.get_config()
        k, s = cfg["kernel_size"][0], cfg["strides"][0]
        if isinstance(layer, keras.layers.DepthwiseConv2D):
            W = np.transpose(kern[:, :, :, 0], (2, 0, 1))[:, None]; group, cout = c, c
        else:
            W = np.transpose(kern, (3, 2, 0, 1)); group, cout = 1, kern.shape[3]
        pt, pb, ho = same_pads(h, k, s); pl, pr, wo = same_pads(w, k, s)
        inits.extend([numpy_helper.from_array(W.astype(np.float32), name + ".weight"),
                      numpy_helper.from_array(bias.astype(np.float32), name + ".bias")])
        y = "output" if last else name + ".out"
        nodes.append(helper.make_node("Conv", [x, name + ".weight", name + ".bias"], [y], name=name,
                                      kernel_shape=[k, k], strides=[s, s], pads=[pt, pl, pb, pr],
                                      group=group, dilations=[1, 1]))
        if cfg.get("activation") == "relu":
            nodes.append(helper.make_node("Relu", [y], [name + ".relu"], name=name + "_relu")); y = name + ".relu"
        return y, ho, wo, cout
    x, h, w, c = conv("stem_conv", x, h, w, c)
    x, h, w, c = conv("downsample_dw", x, h, w, c)
    x, h, w, c = conv("expand_pw", x, h, w, c)
    b = 1
    while f"dw_{b}" in [l.name for l in model.layers]:
        y, *_ = conv(f"dw_{b}", x, h, w, c)
        y, *_ = conv(f"pw_{b}", y, h, w, c)
        nodes.append(helper.make_node("Add", [x, y], [f"add_{b}.out"], name=f"add_{b}"))
        nodes.append(helper.make_node("Relu", [f"add_{b}.out"], [f"relu_{b}.out"], name=f"relu_{b}"))
        x = f"relu_{b}.out"; b += 1
    x, h, w, c = conv("grid_predictions", x, h, w, c, last=True)
    g = helper.make_graph(nodes, "edgeguard_detector",
                          [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, IMAGE_H, IMAGE_W])],
                          [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, c, h, w])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="edgeguard")
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    return m

FLOAT_ONNX = OUT / "edgeguard_aidge_v2_float.onnx"
onnx_model = keras_to_onnx(kmodel, FLOAT_ONNX)
ops = {}
for n in onnx_model.graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
print(f"{FLOAT_ONNX.name}: {len(onnx_model.graph.node)} nodes {ops}")
""")

md(r"""
## 4. Import into Aidge (float32) and check against Keras

`aidge_onnx.load_onnx` builds an Aidge graph. Then the usual clean-up from the `aidge_export_colibry` examples
runs (remove Flatten, fuse BatchNorm, expand meta-operators), and the graph is compiled for the CPU backend.
Running the 160 validation frames through Aidge must give the same numbers as Keras.
""")

code(r"""
import aidge_core
import aidge_backend_cpu  # noqa: F401  (registers the CPU kernels)
import aidge_onnx
import aidge_quantization
import aidge_export_colibry
from importlib.metadata import version
aidge_core.Log.set_console_level(aidge_core.Level.Error)   # Aidge prints one notice per node otherwise
print("aidge_core", version("aidge_core"), "| aidge_quantization", version("aidge_quantization"),
      "| aidge_export_colibry", version("aidge_export_colibry"), "| colibry-npu", version("colibry-npu"))

def aidge_graph(onnx_path):
    g = aidge_onnx.load_onnx(str(onnx_path))
    aidge_core.remove_flatten(g)
    aidge_core.fuse_batchnorm(g)
    aidge_core.expand_metaops(g)
    g.compile("cpu", aidge_core.dtype.float32, dims=[[1, 1, IMAGE_H, IMAGE_W]])
    return g

def aidge_forward(graph, tensor):
    aidge_core.SequentialScheduler(graph).forward(True, [tensor])
    o = graph.get_ordered_outputs()[0]
    # np.array copies the output: the next forward pass reuses Aidge's buffer
    return np.array(o[0].get_operator().get_output(o[1]), np.float32)

def run_float(graph, img_u8):
    t = aidge_core.Tensor(np.ascontiguousarray(img_u8[None, None] / 255.0, dtype=np.float32))
    t.to_backend("cpu")
    return aidge_forward(graph, t)[0].transpose(1, 2, 0)       # [30, 40, 5] like Keras

float_graph = aidge_graph(FLOAT_ONNX)
aidge_float_out = np.stack([run_float(float_graph, im) for im in val_imgs])
diff = np.abs(aidge_float_out - keras_out).max()
print(f"Aidge float32 vs Keras, max |difference| over {len(val_imgs)} frames: {diff:.2e}")
assert diff < 1e-3
""")

md(r"""
## 5. Post-training quantization to int8 in Aidge

This is the quantization of the official `aidge_export_colibry` flow (as in its `30_bike_vision` example):

- **int8 weights and activations, int32 biases**, one scale per tensor (the NNPA has no per-channel scales);
- calibration on the 64 images, plus one white and one black frame, so the input range is exactly [0, 1];
- `Clipping.MAX`: each activation range is the largest value seen during calibration;
- calibration with batch 1, as in the `10_hello_world` example. With batch-16 calibration, a later batch-1
  forward pass kept returning the same output for every image (Aidge 0.10).

On the chip, the int8 input is `round(pixel/255 × 127)`. The compiler turns that into the NNPA's raw-input
scaler (`scaling_din 2040, offset_din 257`), so the firmware just hands the camera bytes to the NNPA.
""")

code(r"""
calib = []
for x in [im / 255.0 for im in calib_imgs] + [np.ones((IMAGE_H, IMAGE_W)), np.zeros((IMAGE_H, IMAGE_W))]:
    t = aidge_core.Tensor(np.ascontiguousarray(x[None, None], dtype=np.float32))
    t.to_backend("cpu")
    calib.append(t)

int8_graph = float_graph.clone()
aidge_quantization.auto_assign_node_precision(graphview=int8_graph, act_precision=aidge_core.dtype.int8,
                                              weight_precision=aidge_core.dtype.int8,
                                              bias_precision=aidge_core.dtype.int32)
with contextlib.redirect_stdout(io.StringIO()):     # the PTQ prints one line per node
    aidge_quantization.quantize_network(network=int8_graph, calibration_set=calib,
                                        clipping_mode=aidge_quantization.Clipping.MAX, no_quant=False,
                                        optimize_signs=False, single_shift=False, fold_graph=False,
                                        fake_quantize=False, verbose=False, dequantize=True)

def quant_input(img_u8):                 # what the NNPA input scaler does to a camera byte
    return np.round(img_u8 / 255.0 * 127).astype(np.int8)

def run_int8(graph, img_u8):
    t = aidge_core.Tensor(quant_input(img_u8)[None, None])
    t.to_dtype(aidge_core.dtype.int8)
    return aidge_forward(graph, t)[0].transpose(1, 2, 0)

int8_out = np.stack([run_int8(int8_graph, im) for im in val_imgs])

# Output quantization for the firmware: NNPA output byte = int8 + 128; real value = (byte - 128) * scale
deq = [n for n in int8_graph.get_nodes() if n.type() == "Dequantizer"][0]
vals = {}
for m in deq.get_operator().get_micro_graph().get_ordered_nodes():
    for p in m.get_parents():
        if p is not None and p.type() == "Producer":
            vals[m.type()] = float(np.array(p.get_operator().get_output(0)).ravel()[0])
out_scale = vals["Mul"]
print(f"int8 graph run on {len(val_imgs)} frames; output scale {out_scale:.9f}, zero point 128")

# The firmware decodes the NNPA output with firmware/model_params.h: it must hold this scale.
params_h = (ROOT / "firmware" / "model_params.h").read_text()
fw_scale = float(re.search(r"EG_OUT_SCALE\s+([\d.eE+-]+)f", params_h).group(1))
fw_zero = int(re.search(r"EG_OUT_ZERO_POINT\s+(\d+)", params_h).group(1))
print(f"firmware/model_params.h: EG_OUT_SCALE {fw_scale}, EG_OUT_ZERO_POINT {fw_zero}")
assert abs(fw_scale - out_scale) <= 1e-6 * out_scale and fw_zero == 128, "model_params.h does not match this model"
print(f"int8 vs float32 logits: mean |difference| {np.abs(int8_out - aidge_float_out).mean():.3f}")
""")

md(r"""
## 6. F1 score on the board validation set: float32 vs int8

Decoding is the same as in the firmware's post-processing:
- objectness = sigmoid(logit);
- the box centre is the cell plus sigmoid(offset); width and height are sigmoid(w), sigmoid(h) of the image;
- then non-maximum suppression at IoU 0.5.

Detections and labels are matched one-to-one, greedily, at **IoU ≥ 0.5**. People under 16 px tall are
optional: missing them is not an error, and a detection on one is not a false positive. **0.5** is the
firmware's detection threshold.
""")

code(r"""
def decode(raw, score_floor=0.05, nms_iou=0.5):
    rows, cols = np.meshgrid(np.arange(GRID_H, dtype=np.float32), np.arange(GRID_W, dtype=np.float32), indexing="ij")
    v = 1 / (1 + np.exp(-np.clip(raw[..., 1:5], -30, 30)))
    s = 1 / (1 + np.exp(-np.clip(raw[..., 0], -30, 30)))
    cx, cy = (cols + v[..., 0]) / GRID_W, (rows + v[..., 1]) / GRID_H
    w, h = v[..., 2], v[..., 3]
    boxes = np.stack([np.clip(cx - w / 2, 0, 1), np.clip(cy - h / 2, 0, 1),
                      np.clip(cx + w / 2, 0, 1), np.clip(cy + h / 2, 0, 1)], -1).reshape(-1, 4)
    s = s.reshape(-1)
    keep = s >= score_floor
    boxes, s = boxes[keep], s[keep]
    if not len(s):
        return []
    sel = tf.image.non_max_suppression(boxes[:, [1, 0, 3, 2]], s, 100, nms_iou, score_floor).numpy()
    return [(boxes[i], float(s[i])) for i in sel]

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

def evaluate(dets_all, gts_all, thr):
    tp = fp = fn = 0
    for dets, gt in zip(dets_all, gts_all):
        gx = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, h * IMAGE_H) for cx, cy, w, h in gt]
        req = [g for g in gx if g[4] >= MIN_POS_H]
        opt = [g for g in gx if g[4] < MIN_POS_H]
        used = set()
        for box, _ in [d for d in dets if d[1] >= thr]:
            best, bi = 0, -1
            for i, g in enumerate(req):
                if i not in used and iou(box, g) > best:
                    best, bi = iou(box, g), i
            if bi >= 0 and best >= 0.5:
                tp += 1; used.add(bi)
            elif not any(iou(box, g) >= 0.5 for g in opt):
                fp += 1
        fn += len(req) - len(used)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-12),
                fp_per_image=fp / len(gts_all))

results = {}
dets = {}
for name, raw in [("float32 (Aidge)", aidge_float_out), ("int8 (Aidge PTQ)", int8_out)]:
    dets[name] = [decode(r) for r in raw]
    results[name] = {thr: evaluate(dets[name], val_gts, thr) for thr in (0.4, 0.5)}

print(f"{'model':18s} {'thr':>4s} {'F1':>6s} {'prec.':>6s} {'recall':>6s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'FP/img':>7s}")
for name, by_thr in results.items():
    for thr, r in by_thr.items():
        print(f"{name:18s} {thr:4.1f} {r['f1']:6.3f} {r['precision']:6.3f} {r['recall']:6.3f} "
              f"{r['tp']:4d} {r['fp']:4d} {r['fn']:4d} {r['fp_per_image']:7.3f}")
F1_INT8 = results["int8 (Aidge PTQ)"][0.5]["f1"]
F1_FLOAT = results["float32 (Aidge)"][0.5]["f1"]
print(f"\nF1 @ 0.5 on the {len(val_imgs)} board frames: float32 {F1_FLOAT:.3f} -> int8 {F1_INT8:.3f}")
""")

code(r"""
fig, axs = plt.subplots(1, len(show), figsize=(3 * len(show), 2.3))
for ax, i in zip(axs, show):
    d = [x for x in dets["int8 (Aidge PTQ)"][i] if x[1] >= 0.5]
    draw_boxes(ax, val_imgs[i], cxcywh_to_xyxy(val_gts[i]), "lime")
    draw_boxes(ax, val_imgs[i], [b for b, _ in d], "red", [s for _, s in d])
fig.suptitle("int8 detections (red, score) and labels (green)"); plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Export to the ColibryNPU with `aidge_export_colibry`

`fuse_to_metaop(graph, "@NNPA")` groups the quantized graph into one NNPA meta-operator. Then
`aidge_export_colibry.export(..., dtype="int8")` calls the Colibry compiler (`colibry-npu`). The compiler
writes the bitstream `dnn/aidge_model_bitstream.nnpa` and reports the memory, cycles and energy.

As in the export's examples, one forward pass runs before the fusion: the export's memory manager needs the
tensor sizes. The compiler's report is kept in `outputs/export_log.txt` and read in step 8.

The new `.nnpa` is then compared with the one in `firmware/bin/`, which is flashed on the board at 0x20000.
""")

code(r"""
EXPORT_DIR = OUT / "colibry_export"
run_int8(int8_graph, calib_imgs[0])                      # sets dims and data before fusing
inp = aidge_core.Tensor(quant_input(calib_imgs[0])[None, None])
inp.to_dtype(aidge_core.dtype.int8)
aidge_core.fuse_to_metaop(int8_graph, "@NNPA")
if EXPORT_DIR.exists():
    import shutil; shutil.rmtree(EXPORT_DIR)

# The Colibry compiler reports through Python logging (root logger): collect its lines,
# and hide the export's progress output (stdout) so the cell stays readable.
import logging
class Collect(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO); self.lines = []
    def emit(self, record):
        self.lines.append(f"*** {record.levelname}: {record.getMessage()}")
root, collect = logging.getLogger(), Collect()
levels = [(h, h.level) for h in root.handlers]
for h, _ in levels:
    h.setLevel(logging.ERROR)
root.addHandler(collect)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        aidge_export_colibry.export(graph=int8_graph, input_tensors=[inp], export_folder=str(EXPORT_DIR), dtype="int8")
finally:
    root.removeHandler(collect)
    for h, lvl in levels:
        h.setLevel(lvl)
export_log = "\n".join(collect.lines)
(OUT / "export_log.txt").write_text(export_log + "\n")
for line in export_log.splitlines():
    if line.startswith("*** INFO") and not line.startswith("*** INFO: Writing"):
        print(line)

NNPA = EXPORT_DIR / "dnn" / "aidge_model_bitstream.nnpa"
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
print(f"\n{NNPA.relative_to(ROOT)}: {NNPA.stat().st_size} bytes, md5 {md5(NNPA)}")
print(f"{SHIPPED_NNPA.relative_to(ROOT)}: {SHIPPED_NNPA.stat().st_size} bytes, md5 {md5(SHIPPED_NNPA)}")
print("identical to the flashed model:", md5(NNPA) == md5(SHIPPED_NNPA))
fw_md5 = re.search(r'EG_MODEL_NNPA_MD5\s+"([0-9a-f]+)"', params_h).group(1)
print("firmware/model_params.h is for this .nnpa (EG_MODEL_NNPA_MD5):", fw_md5 == md5(NNPA))
assert md5(NNPA) == md5(SHIPPED_NNPA) == fw_md5
""")

md(r"""
## 8. Memory, parameters, activations, cycles and energy

- **Weights:** the parameter count comes from the model. Its size is shown in three forms:
  - float32: 4 bytes per parameter;
  - int8 as quantized: weights 1 byte, biases int32 = 4 bytes;
  - on the chip: the NNPA configuration the compiler writes. It holds the weights, the biases and the layer
    set-up in 16-byte words.
- **Peak activations:** the compiler reports the data memory the NNPA needs, in 16-byte words. The
  notebook also computes it from the graph with a simple liveness pass. A tensor stays in memory until its
  last consumer has run, at 1 byte per value in int8, and a ReLU shares its buffer with the layer before
  it. The peak is inside a residual block: the block input, the depthwise output and the pointwise output
  (3 × 40×30×32 bytes) are all live at once.
- **Cycles and energy:** the compiler's estimate for one inference on the NNPA (VDD 0.8 V). The time uses the
  firmware's 40 MHz NNPA clock.
""")

code(r"""
def grab(pattern, cast=float):
    m = re.search(pattern, export_log)
    return cast(m.group(1)) if m else None

cfg_bytes = grab(r"configuration uses (\d+) bytes", int)
cfg_words = grab(r"bytes, (\d+) words", int)
data_words = grab(r"Inference requires (\d+) data words", int)
cycles = grab(r"Inference requires (\d+) cycles", int)
energy_uj = grab(r"\(rough estimation, VDD=0\.8V\): ([\d.]+) uJ")
fits = "fits the Colibry memory constraints" in export_log
word = cfg_bytes // cfg_words                          # 16 bytes per NNPA word

# peak activations from the graph (int8: 1 byte per value), tensors freed after their last consumer
shapes = {"input": (1, IMAGE_H, IMAGE_W)}
for n in onnx_model.graph.node:                          # nodes are in execution order
    i0 = shapes[n.input[0]]
    if n.op_type == "Conv":
        cout = next(t for t in onnx_model.graph.initializer if t.name == n.input[1]).dims[0]
        s = [a.ints for a in n.attribute if a.name == "strides"][0][0]
        shapes[n.output[0]] = (cout, -(-i0[1] // s), -(-i0[2] // s))
    else:
        shapes[n.output[0]] = i0
size = {k: int(np.prod(v)) for k, v in shapes.items()}
last_use = {}
for i, n in enumerate(onnx_model.graph.node):
    for t in n.input:
        if t in size:
            last_use[t] = i
live, peak, peak_at = {"input"}, 0, None
for i, n in enumerate(onnx_model.graph.node):
    if n.op_type == "Relu":                              # fused into the Conv/Add before it on the NNPA:
        live.discard(n.input[0])                         # same buffer, no extra memory
    live.add(n.output[0])
    total = sum(size[t] for t in live)
    if total > peak:
        peak, peak_at = total, n.name
    live = {t for t in live if last_use.get(t, 1 << 30) > i}

kib = lambda b: b / 1024                                 # 1 kB = 1024 B in this report
fp32_bytes = n_params * 4
int8_bytes = (n_params - n_bias) * 1 + n_bias * 4
summary = {
    "parameters": n_params, "weights": n_params - n_bias, "biases": n_bias,
    "weights_fp32_bytes": fp32_bytes, "weights_int8_bytes": int8_bytes,
    "nnpa_config_bytes": cfg_bytes, "nnpa_config_words": cfg_words,
    "peak_activations_bytes_compiler": data_words * word, "peak_activations_words_compiler": data_words,
    "peak_activations_bytes_graph": peak, "peak_activations_at": peak_at,
    "cycles": cycles, "inference_ms_at_40MHz": cycles / NNPA_CLOCK_HZ * 1e3, "energy_uJ": energy_uj,
    "fits_colibry_memory": fits, "f1_board_val_float32": F1_FLOAT, "f1_board_val_int8": F1_INT8,
    "output_scale": out_scale, "output_zero_point": 128, "nnpa_md5": md5(NNPA),
}
(OUT / "model_summary.json").write_text(json.dumps(summary, indent=1))

print("(1 kB = 1024 B)")
print(f"Parameters            {n_params:,}  ({n_params - n_bias:,} weights + {n_bias} biases)")
print(f"Weight memory float32 {fp32_bytes:,} B = {kib(fp32_bytes):.1f} kB")
print(f"Weight memory int8    {int8_bytes:,} B = {kib(int8_bytes):.1f} kB  (int8 weights + int32 biases), "
      f"{fp32_bytes / int8_bytes:.1f}x smaller")
print(f"NNPA configuration    {cfg_bytes:,} B = {kib(cfg_bytes):.1f} kB  ({cfg_words} words of {word} B: "
      f"weights, biases and layer set-up)")
print(f"Peak activations      {data_words * word:,} B = {kib(data_words * word):.1f} kB  "
      f"(compiler: {data_words} data words); graph liveness: {peak:,} B at {peak_at}")
print(f"NNPA memory in total  {kib(cfg_bytes + data_words * word):.1f} kB of 640 kB; fits: {fits}")
print(f"Cycles                {cycles:,} per inference = {cycles / NNPA_CLOCK_HZ * 1e3:.1f} ms at 40 MHz "
      f"(measured on the board: 32.7 ms)")
print(f"Energy (NNPA only)    {energy_uj} uJ per inference (compiler estimate, VDD 0.8 V)")
print(f"F1 @ 0.5, board val   float32 {F1_FLOAT:.3f}, int8 {F1_INT8:.3f}")
print(f"\nNotebook run time: {time.time() - t_start:.0f} s")
""")

md(r"""
## 9. From the `.nnpa` to the counter on the board

The `firmware/` folder holds the C code that runs on the ColibryNPU's RISC-V. It is built with the ColibryNPU
SDK, and the README gives the build and flash commands. Per frame it does the following:

1. **Acquisition:** the PAG7920 camera writes a 160×120 frame into the NNPA memory.
2. **Inference:** the `.nnpa` from step 7, loaded from flash at 0x20000. 32.7 ms measured on the board.
3. **Post-processing** on the RISC-V (`edgeguard_postproc.c`):
   - the same decoding as step 6, with the output scale above (`firmware/model_params.h`);
   - a background gate that drops static false boxes;
   - a tracker, and counting of each crossing of the virtual line.
4. **Communication:** in/out counts over BLE every second and at each change. The `mac_receiver/` page
   shows them.

**Results on the board** (BLE-only build `lp5_cont_f15_idle15_aidge_v2_official`):
- 15 frames per second;
- 32.7 ms per inference;
- 0.59 mA at 3.7 V = **2.2 mW** for the whole board;
- F1 0.74 for the int8 model on the board validation frames (step 6).
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells")
