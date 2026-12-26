#!/usr/bin/env python3
"""EdgeGuard Keras detector -> float32 ONNX (NCHW), the input to the AIDGE pipeline.

Two steps, because TensorFlow and AIDGE live in different venvs:

    ~/colibry-cnn-env/bin/python tools/aidge/keras_to_onnx.py dump  model.keras weights.npz
    ~/venvs/aidge/bin/python     tools/aidge/keras_to_onnx.py build weights.npz model_float.onnx

The graph is rebuilt op by op from the known architecture (training/edgeguard_model.py):
Conv (3x3 s2), depthwise Conv (group=C), Conv 1x1, Add, Relu only, all
ColibryNPU-supported. TensorFlow "same" padding with stride 2 pads only at the
bottom/right; that is reproduced with explicit ONNX pads. Input [1,1,120,160]
in [0,1] (pixel/255), output [1,5,30,40] raw logits.
"""
import sys
from pathlib import Path

import numpy as np


def dump(keras_path, npz_path):
    # Rebuild the architecture and load only the weights: models saved by
    # Keras 3 (edgeguard_v2.keras) do not load as a whole model in tf_keras.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
    from edgeguard_model import build_edgeguard_model
    m = build_edgeguard_model()
    m.load_weights(keras_path)
    out = {}
    order = []
    for layer in m.layers:
        w = layer.get_weights()
        if not w:
            continue
        cfg = layer.get_config()
        order.append(layer.name)
        out[layer.name + "/kernel"] = w[0]
        out[layer.name + "/bias"] = w[1]
        out[layer.name + "/meta"] = np.array([cfg["kernel_size"][0], cfg["strides"][0],
                                              1 if layer.__class__.__name__ == "DepthwiseConv2D" else 0,
                                              1 if cfg.get("activation") == "relu" else 0])
    out["__order__"] = np.array(order)
    np.savez(npz_path, **out)
    print(f"{len(order)} layers -> {npz_path}")


def same_pads(size, k, s):
    out = -(-size // s)
    total = max((out - 1) * s + k - size, 0)
    return total // 2, total - total // 2, out


def build(npz_path, onnx_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    z = np.load(npz_path)
    order = list(z["__order__"])
    nodes, inits = [], []
    h, w, c = 120, 160, 1
    x = "input"

    def conv(name, x, h, w, c):
        k, s, dw, relu = (int(v) for v in z[name + "/meta"])
        kern, bias = z[name + "/kernel"], z[name + "/bias"]
        if dw:   # keras (kh, kw, C, 1) -> onnx (C, 1, kh, kw), group=C
            W = np.transpose(kern[:, :, :, 0], (2, 0, 1))[:, None]
            group, cout = c, c
        else:    # keras (kh, kw, Cin, Cout) -> onnx (Cout, Cin, kh, kw)
            W = np.transpose(kern, (3, 2, 0, 1))
            group, cout = 1, kern.shape[3]
        pt, pb, ho = same_pads(h, k, s)
        pl, pr, wo = same_pads(w, k, s)
        inits.append(numpy_helper.from_array(W.astype(np.float32), name + ".weight"))
        inits.append(numpy_helper.from_array(bias.astype(np.float32), name + ".bias"))
        y = name + ".out"
        nodes.append(helper.make_node("Conv", [x, name + ".weight", name + ".bias"], [y], name=name,
                                      kernel_shape=[k, k], strides=[s, s], pads=[pt, pl, pb, pr],
                                      group=group, dilations=[1, 1]))
        if relu:
            nodes.append(helper.make_node("Relu", [y], [name + ".relu"], name=name + "_relu"))
            y = name + ".relu"
        return y, ho, wo, cout

    x, h, w, c = conv("stem_conv", x, h, w, c)
    x, h, w, c = conv("downsample_dw", x, h, w, c)
    x, h, w, c = conv("expand_pw", x, h, w, c)
    b = 1
    while f"dw_{b}" in order:
        y, _, _, _ = conv(f"dw_{b}", x, h, w, c)
        y, _, _, _ = conv(f"pw_{b}", y, h, w, c)
        nodes.append(helper.make_node("Add", [x, y], [f"add_{b}.out"], name=f"add_{b}"))
        nodes.append(helper.make_node("Relu", [f"add_{b}.out"], [f"relu_{b}.out"], name=f"relu_{b}"))
        x = f"relu_{b}.out"
        b += 1
    x, h, w, c = conv("grid_predictions", x, h, w, c)
    nodes.append(helper.make_node("Identity", [x], ["output"], name="output_id"))
    g = helper.make_graph(nodes, "edgeguard_detector",
                          [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 120, 160])],
                          [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, c, h, w])], inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="edgeguard")
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    print(f"{len(nodes)} nodes, {b - 1} blocks, output [1,{c},{h},{w}] -> {onnx_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("dump", "build"):
        sys.exit(__doc__)
    (dump if sys.argv[1] == "dump" else build)(sys.argv[2], sys.argv[3])
