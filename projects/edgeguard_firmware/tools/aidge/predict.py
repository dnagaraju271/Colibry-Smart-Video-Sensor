#!/usr/bin/env python3
"""Raw detector outputs on a dataset split, for tools/aidge/eval_raw.py.

    ~/venvs/aidge/bin/python tools/aidge/predict.py --kind aidge_float --model m_float.onnx \
        --images ~/edgeguard_data/board_cam_v1/images/val --out raw.npz
    --kind aidge_fakequant --model m_float.onnx --calib DIR --n 64   (AIDGE's own uint8 simulation)
    --kind onnx            --model m_uint8_qdq.onnx                   (the QDQ file the compiler gets)

Output: npz with names (image stems) and raw [N,30,40,5] logits (NHWC, like Keras).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aidge_ptq as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["aidge_float", "aidge_fakequant", "onnx"])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()

    files = sorted(args.images.glob("*.png"))
    if args.kind == "onnx":
        import onnxruntime as ort
        s = ort.InferenceSession(str(args.model))
        run = lambda x: s.run(None, {"input": x})[0]  # noqa: E731
    else:
        g = (P.load_graph(args.model) if args.kind == "aidge_float"
             else P.run_ptq(args.model, P.image_files(args.calib, args.n), fake=True))
        run = lambda x: P.aidge_run(g, x)  # noqa: E731
    raw = np.stack([np.transpose(run(P.load_x(f))[0], (1, 2, 0)) for f in files])
    np.savez_compressed(args.out, names=np.array([f.stem for f in files]), raw=raw)
    print(f"{args.kind}: {len(files)} images -> {args.out}")


if __name__ == "__main__":
    main()
