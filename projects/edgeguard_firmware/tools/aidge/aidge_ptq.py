#!/usr/bin/env python3
"""AIDGE post-training quantization (uint8) of the EdgeGuard float ONNX, and
export as a standard QDQ ONNX for the ColibryNPU compiler (nnpa-compiler).

    ~/venvs/aidge/bin/python tools/aidge/aidge_ptq.py model_float.onnx model_uint8_qdq.onnx \
        --calib ~/edgeguard_data/board_cam_v1/images/train --n 64

What AIDGE does (aidge_quantization.PTQ, AIDGE 0.11.2):
  calibration on --n training images, MaxClipping, uint8 activations with a
  zero point, int8 weights, PER-TENSOR scales (the NNPA has no per-channel
  quantization), int32 bias/accumulators. AIDGE picks every scale and zero
  point; nothing here re-calibrates.

Why the QDQ file is written here and not by aidge_quantization.set_to_qdq():
  with asymmetric uint8, AIDGE's PTQ replaces each ReLU by a Clip on the
  quantized values, and set_to_qdq() in 0.11.2 then fails ("Cannot treat
  operator of type Clip"). So this script reads AIDGE's quantizers instead.
  Each one computes q = clip(x * mul + add, -128, 127) in a signed domain (the
  uint8 byte is q + 128). Chaining mul/add along the graph gives the absolute
  scale M and offset a of every tensor:
      real = (q - a) / M   ->   uint8 scale = 1 / M, zero point = a + 128.
  The ONNX is then the float graph with QuantizeLinear/DequantizeLinear pairs
  carrying exactly those values, plus int8 weights / int32 biases quantized with
  AIDGE's weight scales. Ops: Conv, Relu, Add, Q/DQ: all ColibryNPU-supported.

Also writes <out>.qparams.json (scales/zero points per tensor, the output
scale and zero point for model_params) and, with --check N, compares the QDQ
ONNX (onnxruntime) against AIDGE's own fake-quantized graph on N images.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

import aidge_core as ac
import aidge_backend_cpu  # noqa: F401  (registers the CPU kernels)
import aidge_onnx
import aidge_quantization as aq


# ------------------------------------------------------------------ data
def image_files(folder, n, seed=0):
    files = sorted(Path(folder).glob("*.png"))
    random.Random(seed).shuffle(files)
    return files[:n]


def load_x(f):
    return np.asarray(Image.open(f).convert("L"), np.float32)[None, None] / 255.0


def to_tensor(x):
    t = ac.Tensor(np.ascontiguousarray(x, dtype=np.float32))
    t.set_backend("cpu")
    return t


def load_graph(float_onnx):
    g = aidge_onnx.load_onnx(str(float_onnx))
    g.set_backend("cpu")
    g.set_datatype(ac.dtype.float32)
    g.forward_dims([[1, 1, 120, 160]], True)
    return g


def run_ptq(float_onnx, calib_files, fake):
    g = load_graph(float_onnx)
    calib = [to_tensor(load_x(f)) for f in calib_files]
    # a white and a black frame: the input range is exactly [0, 1] ->
    # input scale 1/255, zero point 0 (the NNPA input byte is the raw pixel)
    calib += [to_tensor(np.ones((1, 1, 120, 160))), to_tensor(np.zeros((1, 1, 120, 160)))]
    ptq = aq.PTQ(g, verbose=False,
                 activation_precision=ac.dtype.uint8,
                 weight_precision=ac.dtype.int8,
                 accumulation_precision=ac.dtype.int32,
                 use_zero_point=True,
                 channel_wise=False,
                 constant_folding=False,
                 single_shift_approximation=False,
                 fold_ssa_into_weights=False,
                 fake_quantize=fake,
                 clipping=aq.MaxClipping())
    return ptq.process(calib)


# ------------------------------------------------------------------ AIDGE quantizers
def quantizer_mul_add(node):
    mul = add = None
    for m in node.get_operator().get_micro_graph().get_ordered_nodes():
        for p in m.get_parents():
            if p is not None and p.type() == "Producer":
                v = np.array(p.get_operator().get_output(0)).ravel()
                if m.type() == "Mul":
                    mul = float(v[0])
                elif m.type() == "Add":
                    add = v.astype(np.float64)
    return mul, add


def absolute_params(qg):
    """{quantizer name: (M, a)} for activation quantizers, {weight name: m_w}."""
    act, wscale = {}, {}
    out_of = {}          # aidge node name -> (M, a) of its integer output
    for n in qg.get_ordered_nodes():
        t = n.type()
        if t == "Quantizer":
            par = n.get_parents()[0]
            mul, add = quantizer_mul_add(n)
            if par is not None and par.type() == "Producer":
                if add is not None and len(add) == 1:      # weights (bias quantizers: skipped)
                    wscale[par.name()] = mul
                continue
            if par is None:
                M_in, a_in = 1.0, 0.0                        # graph input, float
            else:
                M_in, a_in = out_of[par.name()]
            M, a = M_in * mul, a_in * mul + float(add[0])
            act[n.name()] = (M, a)
            out_of[n.name()] = (M, a)
        elif t in ("Conv2D", "PaddedConv2D", "ConvDepthWise2D", "PaddedConvDepthWise2D"):
            pin, pw = n.get_parents()[0], n.get_parents()[1]
            M_in, _ = out_of[pin.name()]
            m_w = quantizer_mul_add(pw)[0]
            out_of[n.name()] = (M_in * m_w, 0.0)             # int32 accumulator, bias-corrected
        elif t in ("Clip", "ReLU"):           # AIDGE keeps some ReLUs as ReLU
            out_of[n.name()] = out_of[n.get_parents()[0].name()]
        elif t == "Add":
            (M0, a0), (M1, a1) = (out_of[p.name()] for p in n.get_parents())
            if abs(M0 / M1 - 1) > 1e-4:
                raise RuntimeError(f"{n.name()}: AIDGE add inputs on different scales {M0} {M1}")
            out_of[n.name()] = (M0, a0 + a1)
        elif t == "Identity":
            out_of[n.name()] = out_of[n.get_parents()[0].name()]
    return act, wscale, qg


def pick_tensor_params(qg, act):
    """Map float-ONNX tensor names -> (scale, zero point) of AIDGE's quantizer for it."""
    byname = {n.name(): n for n in qg.get_nodes()}

    def finest_child_quantizer(node_name):
        best = None
        for c in byname[node_name].get_children():
            if c.type() == "Quantizer" and c.name() in act:
                if best is None or act[c.name()][0] > best[0]:
                    best = act[c.name()]
        if best is None:
            raise RuntimeError(f"no quantizer after {node_name}")
        return best

    def sz(Ma):
        M, a = Ma
        zp = int(round(a + 128))
        if not 0 <= zp <= 255:
            raise RuntimeError(f"zero point {zp} out of uint8 range")
        return 1.0 / M, zp

    p = {"input": sz(act["stem_conv_Quantizer_0"])}
    for n in byname:
        node = byname[n]
        if node.type() in ("Clip", "ReLU"):        # post-ReLU tensor
            # float ONNX names: <conv>.relu for conv+relu, relu_k.out for add+relu
            key = f"{n}.out" if n.startswith("relu_") else n.replace("_relu", ".relu")
            p[key] = sz(finest_child_quantizer(n))
        elif n.startswith("pw_") and node.type() in ("Conv2D", "PaddedConv2D"):
            p[f"{n}.out"] = sz(finest_child_quantizer(n))
    p["grid_predictions.out"] = sz(act["output_id_Quantizer_0"])
    return p


# ------------------------------------------------------------------ QDQ ONNX
# nnpa-compiler 0.2.1 links layers by these onnxruntime-style tensor names: it
# strips "_DequantizeLinear_Output" from a layer's input to find its source.
QOUT, DQOUT = "_QuantizeLinear_Output", "_DequantizeLinear_Output"
def build_qdq(float_onnx, tparams, wscale, out_path):
    m = onnx.load(str(float_onnx))
    g = m.graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    new_nodes, new_inits = [], []

    def qparam_inits(name, scale, zp, dtype):
        new_inits.append(numpy_helper.from_array(np.array(scale, np.float32), name + "_scale"))
        new_inits.append(numpy_helper.from_array(np.array(zp, dtype), name + "_zp"))

    def qdq(tensor):
        """tensor (float) -> Q -> DQ -> returns the new float name."""
        s, zp = tparams[tensor]
        qparam_inits(tensor, s, zp, np.uint8)
        new_nodes.append(helper.make_node("QuantizeLinear", [tensor, tensor + "_scale", tensor + "_zp"],
                                          [tensor + QOUT], name=tensor + "_Q"))
        new_nodes.append(helper.make_node("DequantizeLinear", [tensor + QOUT, tensor + "_scale", tensor + "_zp"],
                                          [tensor + DQOUT], name=tensor + "_DQ"))
        return tensor + DQOUT

    renamed = {"input": qdq("input")}
    act_scale = {"input": tparams["input"][0]}
    for node in g.node:
        if node.op_type == "Identity":      # nnpa-compiler has no Identity: the
            continue                        # last DequantizeLinear writes "output"
        ins = [renamed.get(i, i) for i in node.input]
        if node.op_type == "Conv":
            wname, bname = node.input[1], node.input[2]
            conv = node.name
            m_w = wscale[conv + "_weight"]
            s_in = act_scale[node.input[0]]
            wq = np.clip(np.round(inits[wname] * m_w), -128, 127).astype(np.int8)
            bq = np.round(inits[bname] / (s_in / m_w)).astype(np.int32)
            new_inits.append(numpy_helper.from_array(wq, wname + "_q"))
            new_inits.append(numpy_helper.from_array(bq, bname + "_q"))
            qparam_inits(wname, 1.0 / m_w, 0, np.int8)
            qparam_inits(bname, s_in / m_w, 0, np.int32)
            new_nodes.append(helper.make_node("DequantizeLinear", [wname + "_q", wname + "_scale", wname + "_zp"],
                                              [wname + "_dq"], name=wname + "_DQ"))
            new_nodes.append(helper.make_node("DequantizeLinear", [bname + "_q", bname + "_scale", bname + "_zp"],
                                              [bname + "_dq"], name=bname + "_DQ"))
            ins = [ins[0], wname + "_dq", bname + "_dq"]
        new_nodes.append(helper.make_node(node.op_type, ins, list(node.output), name=node.name,
                                          **{a.name: helper.get_attribute_value(a) for a in node.attribute}))
        out = node.output[0]
        if out in tparams:
            renamed[out] = qdq(out)
            act_scale[out] = tparams[out][0]
        elif node.op_type == "Relu" and out not in tparams:
            raise RuntimeError(f"no quantization parameters for {out}")
    for n in new_nodes:
        if n.op_type == "DequantizeLinear" and n.output[0] == "grid_predictions.out" + DQOUT:
            n.output[0] = "output"
    keep = [i for i in g.initializer if not (i.name.endswith(".weight") or i.name.endswith(".bias"))]
    graph = helper.make_graph(new_nodes, g.name, list(g.input), list(g.output), keep + new_inits)
    qm = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="edgeguard-aidge")
    qm.ir_version = 8
    onnx.checker.check_model(qm)
    onnx.save(qm, str(out_path))


# ------------------------------------------------------------------ check
def aidge_run(graph, x):
    s = ac.SequentialScheduler(graph)
    s.forward(data=[to_tensor(x)])
    o = list(graph.get_ordered_outputs())[0]
    return np.array(o[0].get_operator().get_output(o[1]), np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("float_onnx", type=Path)
    ap.add_argument("out_onnx", type=Path)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--check", type=int, default=4, help="compare QDQ ONNX vs AIDGE fake-quant on N images")
    args = ap.parse_args()

    files = image_files(args.calib, args.n)
    qg = run_ptq(args.float_onnx, files, fake=False)
    act, wscale, qg = absolute_params(qg)
    tparams = pick_tensor_params(qg, act)
    build_qdq(args.float_onnx, tparams, wscale, args.out_onnx)
    s_out, zp_out = tparams["grid_predictions.out"]
    meta = {"aidge": ac.get_project_version() if hasattr(ac, "get_project_version") else "",
            "calibration_images": len(files), "clipping": "max", "activations": "uint8 + zero point",
            "weights": "int8 per-tensor", "output_scale": s_out, "output_zero_point": zp_out,
            "input_scale": tparams["input"][0], "input_zero_point": tparams["input"][1],
            "tensors": {k: {"scale": v[0], "zero_point": v[1]} for k, v in tparams.items()},
            "weight_scales": {k: 1.0 / v for k, v in wscale.items()}}
    qp = args.out_onnx.with_suffix(".qparams.json")
    qp.write_text(json.dumps(meta, indent=1))
    print(f"wrote {args.out_onnx} and {qp}: output scale {s_out:.6g} zero point {zp_out}, "
          f"input scale {tparams['input'][0]:.6g} zp {tparams['input'][1]}")

    if args.check:
        import onnxruntime as ort
        fq = run_ptq(args.float_onnx, files, fake=True)
        fl = load_graph(args.float_onnx)
        sess = ort.InferenceSession(str(args.out_onnx))
        for f in image_files(args.calib, args.check, seed=1):
            x = load_x(f)
            y_onnx = sess.run(None, {"input": x})[0]
            y_fq = aidge_run(fq, x)
            y_fl = aidge_run(fl, x)
            print(f"{f.name}: |qdq-aidge_fakequant| max {np.abs(y_onnx - y_fq).max():.4f} "
                  f"(1 LSB = {s_out:.4f}), |qdq-float| max {np.abs(y_onnx - y_fl).max():.4f}")


if __name__ == "__main__":
    main()
