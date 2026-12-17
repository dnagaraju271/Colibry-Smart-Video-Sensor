#!/usr/bin/env python3
"""EdgeGuard -> ColibryNPU through ASYGN's official AIDGE export (aidge_export_colibry,
https://gitlab.eclipse.org/eclipse/aidge/aidge_export_colibry), same flow as its
examples/30_bike_vision: AIDGE PTQ (quantize_network, int8) -> fuse_to_metaop("@NNPA")
-> aidge_export_colibry.export(dtype="int8") -> .nnpa.

Runs in the export's own pinned environment (AIDGE 0.10.0.post3, colibry-npu 0.1.2):

    ~/venvs/aidge/aidge_export_colibry/.venv/bin/python tools/aidge/export_colibry_official.py \
        models/edgeguard_aidge_v1_float.onnx --calib ~/edgeguard_data/board_cam_v1/images/train --n 64 \
        --out ~/edgeguard_data/aidge_work/official_export [--val DIR --raw-out raw.npz]

Input: the float model takes pixel/255 in [0, 1]. AIDGE's int8 input quantizer
(scale 1/127, NNPA byte = q + 128) gives an input range of [-128/127, 1]; the
compiler (sfin 255) turns that into the NNPA's raw-input scaler, so the camera
byte p becomes about 128 + p/2 on the chip: no change in the firmware, but
the input uses 7 bits instead of 8 (the official export supports int8 only).

--val / --raw-out: run AIDGE's quantized graph (the official export's own
reference) on every image and save raw logits [N,30,40,5] for eval_raw.py.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

import aidge_core
import aidge_backend_cpu  # noqa: F401
import aidge_onnx
import aidge_quantization
import aidge_export_colibry


def load_p(f):
    return np.asarray(Image.open(f).convert("L"), np.float32)


def files(folder, n=None, seed=0):
    fs = sorted(Path(folder).glob("*.png"))
    if n:
        random.Random(seed).shuffle(fs)
        fs = fs[:n]
    return fs


def strip_identity(path, workdir):
    """The export has no Identity kernel: let the last Conv write the graph output."""
    import onnx
    m = onnx.load(str(path))
    g = m.graph
    for n in [n for n in g.node if n.op_type == "Identity"]:
        src, dst = n.input[0], n.output[0]
        g.node.remove(n)
        for k in g.node:
            for i, o in enumerate(k.output):
                if o == src:
                    k.output[i] = dst
            for i, x in enumerate(k.input):
                if x == src:
                    k.input[i] = dst
    out = Path(workdir) / (Path(path).stem + "_noid.onnx")
    workdir.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("float_onnx", type=Path)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--raw-out", type=Path, default=None)
    ap.add_argument("--frame", type=Path, default=None, help="one 160x120 PNG (e.g. calib_frame.png)")
    ap.add_argument("--frame-out", type=Path, default=None, help=".npy: expected NNPA output bytes")
    ap.add_argument("--frame-only", action="store_true", help="stop after --frame (no export)")
    args = ap.parse_args()

    model = aidge_onnx.load_onnx(str(strip_identity(args.float_onnx, args.out.parent)))
    aidge_core.remove_flatten(model)
    aidge_core.fuse_batchnorm(model)
    aidge_core.expand_metaops(model)
    model.compile("cpu", aidge_core.dtype.float32, dims=[[1, 1, 120, 160]])

    # Calibration: float input pixel/255 (what the model was trained on),
    # plus a white and a black frame so the input range is exactly [0, 1].
    xs = [load_p(f)[None] / 255.0 for f in files(args.calib, args.n)]
    xs += [np.ones((1, 120, 160), np.float32), np.zeros((1, 120, 160), np.float32)]
    # Batch 1, as in examples/10_hello_world: with batch-16 calibration (30_bike_vision)
    # a later batch-1 forward kept returning the same output for every image (AIDGE 0.10).
    calib = []
    for x in xs:
        t = aidge_core.Tensor(np.ascontiguousarray(x[None], dtype=np.float32))
        t.to_backend("cpu")
        calib.append(t)

    ptq = model.clone()
    aidge_quantization.auto_assign_node_precision(graphview=ptq, act_precision=aidge_core.dtype.int8,
                                                  weight_precision=aidge_core.dtype.int8,
                                                  bias_precision=aidge_core.dtype.int32)
    aidge_quantization.quantize_network(network=ptq, calibration_set=calib,
                                        clipping_mode=aidge_quantization.Clipping.MAX, no_quant=False,
                                        optimize_signs=False, single_shift=False, fold_graph=False,
                                        fake_quantize=False, verbose=False, dequantize=True)

    def quant_in(p):                        # what the NNPA input scaler does to the camera byte
        return np.round(p / 255.0 * 127).astype(np.int8)

    def run(graph, p):
        t = aidge_core.Tensor(quant_in(p)[None, None])
        t.to_dtype(aidge_core.dtype.int8)
        s = aidge_core.SequentialScheduler(graph)
        s.forward(True, [t])
        o = graph.get_ordered_outputs()[0]
        # np.array copies: np.asarray would be a view of AIDGE's output buffer,
        # overwritten by the next forward (all images then looked identical)
        return np.array(o[0].get_operator().get_output(o[1]), np.float32)

    if args.val and args.raw_out:
        vf = files(args.val)
        raw = np.stack([np.transpose(run(ptq, load_p(f))[0], (1, 2, 0)) for f in vf])
        np.savez_compressed(args.raw_out, names=np.array([f.stem for f in vf]), raw=raw)
        print(f"AIDGE int8 reference on {len(vf)} images -> {args.raw_out}")

    # Output quantization for model_params: the NNPA output byte is int8 + 128
    # (last layer has no ReLU -> zero point 128 in the export's Conv.py), and the
    # real value is int8 / (AIDGE's output scaling factor) = (byte - 128) * scale.
    deq = [n for n in ptq.get_nodes() if n.type() == "Dequantizer"]
    out_scale = None
    if len(deq) == 1:                     # real = (int8 - Sub) * Mul, from the micro-graph
        vals = {}
        for m in deq[0].get_operator().get_micro_graph().get_ordered_nodes():
            for p in m.get_parents():
                if p is not None and p.type() == "Producer":
                    vals[m.type()] = float(np.array(p.get_operator().get_output(0)).ravel()[0])
        if vals.get("Sub", 0.0) != 0.0:
            raise SystemExit(f"unexpected output offset {vals}")
        out_scale = vals["Mul"]
        info = {"output_scale": out_scale, "output_zero_point": 128,
                "note": "NNPA output byte = int8 + 128 (last Conv has no ReLU: zero point 128 in "
                        "aidge_export_colibry operators/Conv.py); real = (byte - 128) * output_scale",
                "input": "float pixel/255, int8 scale 1/127; compiler sfin 255 -> scaling_din 2040, offset_din 257",
                "calibration_images": args.n}
        (args.out.parent / "official_export_qparams.json").write_text(json.dumps(info, indent=1))
        print("output quantization:", info)

    if args.frame:                        # board check: this export's own uint8 bytes for one frame
        y = run(ptq, load_p(args.frame))[0]                     # float, [5,30,40]
        q = np.clip(np.round(y / out_scale) + 128, 0, 255).astype(np.uint8).transpose(1, 2, 0)
        np.save(args.frame_out, q)
        (args.frame_out.parent / "official_export_qparams.json").write_text(
            (args.out.parent / "official_export_qparams.json").read_text())
        print(f"reference bytes (HWC uint8) for {args.frame} -> {args.frame_out}")
        if args.frame_only:
            return

    sample = files(args.calib, 1, seed=7)[0]
    run(ptq, load_p(sample))              # as in the examples: dims/data set before fusing
    inp = aidge_core.Tensor(quant_in(load_p(sample))[None, None])
    inp.to_dtype(aidge_core.dtype.int8)
    aidge_core.fuse_to_metaop(ptq, "@NNPA")
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    folder = aidge_export_colibry.export(graph=ptq, input_tensors=[inp], export_folder=str(args.out), dtype="int8")
    print(f"export folder: {folder}")


if __name__ == "__main__":
    main()
