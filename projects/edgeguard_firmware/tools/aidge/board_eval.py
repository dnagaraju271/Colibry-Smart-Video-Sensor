#!/usr/bin/env python3
"""Offline evaluation on the board frames, through the official Aidge flow (2026-12-20).

  run    Keras weights -> ONNX -> Aidge float32 + Aidge PTQ int8 (quantize_network, as
         aidge_export_colibry's examples) -> raw outputs on the 160 board val frames
         (npz). --export DIR also exports the .nnpa with aidge_export_colibry and saves
         the compiler report (bytes, data words, cycles, energy) next to it.
  score  F1 / precision / recall / false boxes per image on the "val" and "test" frames
         of models/board_test_split.json, with two decoders:
           train  the training script's decoder (sigmoid, NMS IoU 0.5, no size or
                  containment rule): the metric used so far (0.736 for aidge_v2);
           fw     a bit-exact copy of the firmware's post-processing on the int8 output
                  bytes (edgeguard_postproc.c: sigmoid LUT, threshold on the objectness
                  byte, min box height 12 px, max 48 candidates, NMS IoU > nms % plus
                  containment > contain % of the smaller box, max 16 boxes).
         Matching for both: greedy one-to-one at IoU >= 0.5; people < 16 px optional.

Runs in the export's environment (aidge 0.10.0.post3, colibry-npu 0.1.2, TF 2.18):

    PY=~/venvs/asygn_pin/bin/python
    $PY tools/aidge/board_eval.py run --weights models/edgeguard_aidge_v2.weights.h5 \
        --calib coco_mix --out runs/v2_cocomix.npz [--export DIR]
    $PY tools/aidge/board_eval.py score runs/v2_cocomix.npz [--thr 0.5 --nms 50 --contain 40]
"""
import argparse
import contextlib
import hashlib
import io
import json
import logging
import os
import random
import re
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FW = HERE.parents[1]
DATASET = Path.home() / "edgeguard_data" / "board_cam_v1"
SPLIT = FW / "models" / "board_test_split.json"
IMAGE_W, IMAGE_H, GRID_W, GRID_H = 160, 120, 40, 30
MIN_POS_H = 16
CALIB_COCO_MIX = Path.home() / "Colibry-Smart-Video-Sensor" / "deliverable" / "ISEP-ISEP-ASYGN" / "data" / "calib"


# ------------------------------------------------------------------ data
def gray(p):
    return np.asarray(Image.open(p).convert("L"), np.uint8)


def board_val():
    split = json.loads(SPLIT.read_text())
    names = sorted(split["val"] + split["test"])
    imgs = np.stack([gray(DATASET / "images" / "val" / f"{n}.png") for n in names])
    gts = []
    for n in names:
        rows = [l.split() for l in (DATASET / "labels" / "val" / f"{n}.txt").read_text().splitlines() if l.strip()]
        gts.append(np.asarray([[float(v) for v in r[1:5]] for r in rows], np.float32).reshape(-1, 4))
    return names, imgs, gts, split


def calib_files(kind, n=64, seed=0):
    if kind == "coco_mix":           # the 64 images of the delivered .nnpa (44 COCO + 20 board)
        return sorted(CALIB_COCO_MIX.glob("*.png"))
    if kind.startswith("board"):     # board TRAIN frames only (first copy of the x3 repeat)
        n = int(kind[5:] or n)
        fs = sorted((DATASET / "images" / "train").glob("bc_r0_*.png"))
        random.Random(seed).shuffle(fs)
        return sorted(fs[:n])
    raise SystemExit(f"unknown calibration set {kind}")


# ------------------------------------------------------------------ model
def keras_model(weights):
    with quiet_fd2():
        import tf_keras as keras  # noqa: F401
        sys.path.insert(0, str(FW / "training"))
        from edgeguard_model import build_edgeguard_model
    m = build_edgeguard_model()
    m.load_weights(str(weights))
    return m


@contextlib.contextmanager
def quiet_fd2():
    sys.stderr.flush()
    saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2); os.close(saved); os.close(null)


def to_onnx(model, path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import tf_keras as keras

    def same_pads(size, k, s):
        out = -(-size // s)
        total = max((out - 1) * s + k - size, 0)
        return total // 2, total - total // 2, out
    nodes, inits = [], []
    names = [l.name for l in model.layers]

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
    x, h, w, c = conv("stem_conv", "input", IMAGE_H, IMAGE_W, 1)
    x, h, w, c = conv("downsample_dw", x, h, w, c)
    x, h, w, c = conv("expand_pw", x, h, w, c)
    b = 1
    while f"dw_{b}" in names:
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


def aidge_run(args):
    with quiet_fd2():
        import aidge_core
        import aidge_backend_cpu  # noqa: F401
        import aidge_onnx
        import aidge_quantization
        import aidge_export_colibry
    aidge_core.Log.set_console_level(aidge_core.Level.Error)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    km = keras_model(args.weights)
    onnx_path = out.with_suffix(".onnx")
    to_onnx(km, onnx_path)
    names, imgs, gts, split = board_val()

    g = aidge_onnx.load_onnx(str(onnx_path))
    aidge_core.remove_flatten(g); aidge_core.fuse_batchnorm(g); aidge_core.expand_metaops(g)
    g.compile("cpu", aidge_core.dtype.float32, dims=[[1, 1, IMAGE_H, IMAGE_W]])

    def fwd(graph, t):
        aidge_core.SequentialScheduler(graph).forward(True, [t])
        o = graph.get_ordered_outputs()[0]
        return np.array(o[0].get_operator().get_output(o[1]), np.float32)[0].transpose(1, 2, 0)

    def run_float(img):
        t = aidge_core.Tensor(np.ascontiguousarray(img[None, None] / 255.0, dtype=np.float32)); t.to_backend("cpu")
        return fwd(g, t)
    raw_f = np.stack([run_float(im) for im in imgs])

    cf = calib_files(args.calib)
    calib = []
    for x in [gray(f) / 255.0 for f in cf] + [np.ones((IMAGE_H, IMAGE_W)), np.zeros((IMAGE_H, IMAGE_W))]:
        t = aidge_core.Tensor(np.ascontiguousarray(x[None, None], dtype=np.float32)); t.to_backend("cpu")
        calib.append(t)
    q = g.clone()
    aidge_quantization.auto_assign_node_precision(graphview=q, act_precision=aidge_core.dtype.int8,
                                                  weight_precision=aidge_core.dtype.int8,
                                                  bias_precision=aidge_core.dtype.int32)
    with contextlib.redirect_stdout(io.StringIO()):
        aidge_quantization.quantize_network(network=q, calibration_set=calib,
                                            clipping_mode=aidge_quantization.Clipping.MAX, no_quant=False,
                                            optimize_signs=False, single_shift=False, fold_graph=False,
                                            fake_quantize=False, verbose=False, dequantize=True)

    def qin(img):
        return np.round(img / 255.0 * 127).astype(np.int8)

    def run_int8(img):
        t = aidge_core.Tensor(qin(img)[None, None]); t.to_dtype(aidge_core.dtype.int8)
        return fwd(q, t)
    raw_q = np.stack([run_int8(im) for im in imgs])
    deq = [n for n in q.get_nodes() if n.type() == "Dequantizer"][0]
    vals = {}
    for m in deq.get_operator().get_micro_graph().get_ordered_nodes():
        for p in m.get_parents():
            if p is not None and p.type() == "Producer":
                vals[m.type()] = float(np.array(p.get_operator().get_output(0)).ravel()[0])
    meta = {"weights": str(args.weights), "calib": args.calib, "calib_n": len(cf),
            "calib_files": [f.name for f in cf], "output_scale": vals["Mul"], "output_zero_point": 128,
            "parameters": int(km.count_params())}

    if args.export:
        exp = Path(args.export)
        run_int8(gray(cf[0]))
        inp = aidge_core.Tensor(qin(gray(cf[0]))[None, None]); inp.to_dtype(aidge_core.dtype.int8)
        aidge_core.fuse_to_metaop(q, "@NNPA")

        class Collect(logging.Handler):
            def __init__(self):
                super().__init__(logging.INFO); self.lines = []

            def emit(self, r):
                self.lines.append(f"*** {r.levelname}: {r.getMessage()}")
        root, col = logging.getLogger(), Collect()
        lv = [(h, h.level) for h in root.handlers]
        for h, _ in lv:
            h.setLevel(logging.ERROR)
        root.addHandler(col)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                aidge_export_colibry.export(graph=q, input_tensors=[inp], export_folder=str(exp), dtype="int8")
        finally:
            root.removeHandler(col)
            for h, l in lv:
                h.setLevel(l)
        log = "\n".join(col.lines)
        (exp / "export_log.txt").write_text(log + "\n")
        nnpa = exp / "dnn" / "aidge_model_bitstream.nnpa"

        def grab(p, cast=float):
            mm = re.search(p, log)
            return cast(mm.group(1)) if mm else None
        meta["export"] = {"nnpa": str(nnpa), "md5": hashlib.md5(nnpa.read_bytes()).hexdigest(),
                          "config_bytes": grab(r"configuration uses (\d+) bytes", int),
                          "config_words": grab(r"bytes, (\d+) words", int),
                          "data_words": grab(r"Inference requires (\d+) data words", int),
                          "cycles": grab(r"Inference requires (\d+) cycles", int),
                          "energy_uJ": grab(r"VDD=0\.8V\): ([\d.]+) uJ"),
                          "fits": "fits the Colibry memory constraints" in log}
    np.savez_compressed(out, names=np.array(names), raw_float=raw_f, raw_int8=raw_q, meta=json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k != "calib_files"}))


# ------------------------------------------------------------------ decoding + scoring
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def decode_train(raw, thr, floor=0.05, nms_iou=0.5):
    """Training-script decoder; greedy NMS (suppress IoU > nms_iou) like tf.image.non_max_suppression."""
    rows, cols = np.meshgrid(np.arange(GRID_H, dtype=np.float32), np.arange(GRID_W, dtype=np.float32), indexing="ij")
    v = 1 / (1 + np.exp(-np.clip(raw[..., 1:5], -30, 30)))
    s = 1 / (1 + np.exp(-np.clip(raw[..., 0], -30, 30)))
    cx, cy = (cols + v[..., 0]) / GRID_W, (rows + v[..., 1]) / GRID_H
    w, h = v[..., 2], v[..., 3]
    boxes = np.stack([np.clip(cx - w / 2, 0, 1), np.clip(cy - h / 2, 0, 1),
                      np.clip(cx + w / 2, 0, 1), np.clip(cy + h / 2, 0, 1)], -1).reshape(-1, 4)
    s = s.reshape(-1)
    order = [i for i in np.argsort(-s, kind="stable") if s[i] >= floor][:100]
    keep = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) <= nms_iou for j in keep):
            keep.append(i)
    return [(boxes[i], float(s[i])) for i in keep if s[i] >= thr]


def decode_fw(raw, scale, thr, nms_pct=50, contain_pct=40, min_h=12):
    """edgeguard_postproc.c on the NNPA output bytes (byte = int8 + 128, zero point 128)."""
    q = np.clip(np.round(raw / scale) + 128, 0, 255).astype(np.int32)              # [30,40,5]
    lut = (1 / (1 + np.exp(-(np.arange(256) - 128) * scale)) * 255 + 0.5).astype(np.int32)
    thr_b = int(thr * 255 + 0.5)
    qthr = next((k for k in range(256) if lut[k] >= thr_b), 256)
    cand = []
    for r, c in zip(*np.nonzero(q[..., 0] >= qthr)):           # row-major order, like the C loops
        cx = c * 4 + (lut[q[r, c, 1]] * 4 + 127) // 255
        cy = r * 4 + (lut[q[r, c, 2]] * 4 + 127) // 255
        w = (lut[q[r, c, 3]] * IMAGE_W + 127) // 255
        h = (lut[q[r, c, 4]] * IMAGE_H + 127) // 255
        if h < min_h or w < 2:
            continue
        b = (max(0, min(IMAGE_W, cx - w // 2)), max(0, min(IMAGE_H, cy - h // 2)),
             max(0, min(IMAGE_W, cx + (w + 1) // 2)), max(0, min(IMAGE_H, cy + (h + 1) // 2)), int(lut[q[r, c, 0]]))
        if len(cand) < 48:
            cand.append(b)
        else:
            k = min(range(len(cand)), key=lambda i: cand[i][4])
            if b[4] > cand[k][4]:
                cand[k] = b
    cand.sort(key=lambda b: -b[4])                                                   # stable, like the C insertion sort
    dets = []

    def inter(a, b):
        ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        return 0 if ix1 <= ix0 or iy1 <= iy0 else (ix1 - ix0) * (iy1 - iy0)
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    for b in cand:
        if len(dets) >= 16:
            break
        ok = True
        for d in dets:
            it = inter(b, d)
            uni = area(b) + area(d) - it
            if (uni > 0 and it * 100 > nms_pct * uni) or \
               (contain_pct and min(area(b), area(d)) > 0 and it * 100 > contain_pct * min(area(b), area(d))):
                ok = False; break
        if ok:
            dets.append(b)
    return [(np.array([d[0] / IMAGE_W, d[1] / IMAGE_H, d[2] / IMAGE_W, d[3] / IMAGE_H]), d[4] / 255) for d in dets]


def decode_fw_float(raw, thr, nms_pct=50, contain_pct=40, min_h=12):
    """The firmware's rules (threshold, min height, max 48 candidates, NMS + containment, max 16) on
    float logits: sigmoid computed exactly, boxes in pixels. For the float32 model."""
    sg = 1 / (1 + np.exp(-np.clip(raw, -30, 30)))
    cand = []
    for r, c in zip(*np.nonzero(sg[..., 0] >= thr)):
        cx, cy = (c + sg[r, c, 1]) * 4, (r + sg[r, c, 2]) * 4
        w, h = sg[r, c, 3] * IMAGE_W, sg[r, c, 4] * IMAGE_H
        if h < min_h or w < 2:
            continue
        cand.append((max(0, cx - w / 2), max(0, cy - h / 2), min(IMAGE_W, cx + w / 2), min(IMAGE_H, cy + h / 2),
                     float(sg[r, c, 0])))
    cand = sorted(cand, key=lambda b: -b[4])[:48]
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    dets = []
    for b in cand:
        if len(dets) >= 16:
            break
        ok = True
        for d in dets:
            ix, iy = max(0, min(b[2], d[2]) - max(b[0], d[0])), max(0, min(b[3], d[3]) - max(b[1], d[1]))
            it = ix * iy
            if it > nms_pct / 100 * (area(b) + area(d) - it) or \
               (contain_pct and it > contain_pct / 100 * min(area(b), area(d))):
                ok = False; break
        if ok:
            dets.append(b)
    return [(np.array([d[0] / IMAGE_W, d[1] / IMAGE_H, d[2] / IMAGE_W, d[3] / IMAGE_H]), d[4]) for d in dets]


def evaluate(dets_all, gts_all):
    tp = fp = fn = 0
    for dets, gt in zip(dets_all, gts_all):
        gx = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, h * IMAGE_H) for cx, cy, w, h in gt]
        req = [g for g in gx if g[4] >= MIN_POS_H]
        opt = [g for g in gx if g[4] < MIN_POS_H]
        used = set()
        for box, _ in dets:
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
    return {"f1": round(2 * p * r / max(p + r, 1e-12), 4), "precision": round(p, 4), "recall": round(r, 4),
            "tp": tp, "fp": fp, "fn": fn, "fp_per_image": round(fp / max(len(gts_all), 1), 3)}


def score(npz, thr=0.5, nms=50, contain=40, decoder="both", subsets=("val", "test")):
    z = np.load(npz)
    meta = json.loads(str(z["meta"]))
    names, _, gts, split = board_val()
    assert list(z["names"]) == names
    idx = {s: [names.index(n) for n in split[s]] for s in subsets}
    out = {}
    for s, ii in idx.items():
        g = [gts[i] for i in ii]
        if decoder in ("both", "train"):
            out[f"float_train_{s}"] = evaluate([decode_train(z["raw_float"][i], thr, nms_iou=nms / 100) for i in ii], g)
            out[f"int8_train_{s}"] = evaluate([decode_train(z["raw_int8"][i], thr, nms_iou=nms / 100) for i in ii], g)
        if decoder in ("both", "fw"):
            out[f"float_fw_{s}"] = evaluate([decode_fw_float(z["raw_float"][i], thr, nms, contain) for i in ii], g)
            out[f"int8_fw_{s}"] = evaluate([decode_fw(z["raw_int8"][i], meta["output_scale"], thr, nms, contain)
                                            for i in ii], g)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--weights", required=True)
    r.add_argument("--calib", default="coco_mix", help="coco_mix | board64 | boardN")
    r.add_argument("--out", required=True)
    r.add_argument("--export", default=None)
    s = sub.add_parser("score")
    s.add_argument("npz")
    s.add_argument("--thr", type=float, default=0.5)
    s.add_argument("--nms", type=int, default=50)
    s.add_argument("--contain", type=int, default=40)
    s.add_argument("--subsets", default="val,test")
    a = ap.parse_args()
    if a.cmd == "run":
        aidge_run(a)
    else:
        res = score(a.npz, a.thr, a.nms, a.contain, subsets=tuple(a.subsets.split(",")))
        for k, v in res.items():
            print(f"{k:18s} F1 {v['f1']:.3f}  P {v['precision']:.3f}  R {v['recall']:.3f}  "
                  f"TP {v['tp']:3d} FP {v['fp']:3d} FN {v['fn']:3d}  FP/img {v['fp_per_image']:.3f}")


if __name__ == "__main__":
    main()
