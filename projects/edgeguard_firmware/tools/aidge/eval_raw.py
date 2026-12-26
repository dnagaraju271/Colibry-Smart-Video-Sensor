#!/usr/bin/env python3
"""Detection accuracy from raw outputs, with the training script's own decoder and
matching (training/train_edgeguard.py: decode + evaluate, IoU >= 0.5), so the
numbers are comparable with the edgeguard_v2 report.

    ~/colibry-cnn-env/bin/python tools/aidge/eval_raw.py --dataset ~/edgeguard_data/board_cam_v1 \
        --raw float=f.npz uint8=q.npz --tflite v2_uint8=models/edgeguard_v2_uint8.tflite --out report.json

--tflite runs a uint8 TFLite model on the same images (TF interpreter). Scores
are reported on all val images and separately on the board frames (bc_*) and
COCO frames, at thresholds 0.4 (lp5_fast) and 0.5 (firmware default).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from train_edgeguard import decode, evaluate  # noqa: E402

THRESHOLDS = (0.3, 0.4, 0.5, 0.6)


def labels(dataset, names):
    out = []
    for n in names:
        lab = dataset / "labels" / "val" / f"{n}.txt"
        b = [tuple(map(float, l.split()[1:])) for l in lab.read_text().splitlines() if l.strip()]
        out.append(np.asarray(b, np.float32).reshape(-1, 4))
    return out


def tflite_raw(path, dataset, names):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(path))
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    s, zp = o["quantization"]
    raw = []
    for n in names:
        x = np.asarray(Image.open(dataset / "images" / "val" / f"{n}.png").convert("L"), np.uint8)
        it.set_tensor(i["index"], x[None, :, :, None])
        it.invoke()
        raw.append((it.get_tensor(o["index"])[0].astype(np.float32) - zp) * s)
    return np.stack(raw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--raw", nargs="*", default=[], help="label=file.npz from predict.py")
    ap.add_argument("--tflite", nargs="*", default=[], help="label=model.tflite")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    names = sorted(p.stem for p in (args.dataset / "images" / "val").glob("*.png"))
    gts = labels(args.dataset, names)
    models = {}
    for spec in args.raw:
        k, f = spec.split("=", 1)
        z = np.load(f)
        order = {n: i for i, n in enumerate(z["names"])}
        models[k] = z["raw"][[order[n] for n in names]]
    for spec in args.tflite:
        k, f = spec.split("=", 1)
        models[k] = tflite_raw(Path(f), args.dataset, names)

    subsets = {"all": list(range(len(names))),
               "board": [i for i, n in enumerate(names) if n.startswith("bc_") or n.startswith("board_")],
               "coco": [i for i, n in enumerate(names) if not (n.startswith("bc_") or n.startswith("board_"))]}
    report = {"dataset": str(args.dataset), "images": {k: len(v) for k, v in subsets.items()}, "models": {}}
    for k, raw in models.items():
        dets = [decode(r) for r in raw]
        report["models"][k] = {s: [evaluate([dets[i] for i in idx], [gts[i] for i in idx], t) for t in THRESHOLDS]
                               for s, idx in subsets.items() if idx}
    args.out.write_text(json.dumps(report, indent=1))
    print(f"{'model':16s} {'subset':6s} " + " ".join(f"F1@{t}  P/R@{t}         " for t in (0.4, 0.5)))
    for k, r in report["models"].items():
        for s, rows in r.items():
            sel = {row["threshold"]: row for row in rows}
            print(f"{k:16s} {s:6s} " + " ".join(
                f"{sel[t]['f1']:.3f} {sel[t]['precision']:.3f}/{sel[t]['recall']:.3f} fp/img {sel[t]['fp_per_image']:.2f}  "
                for t in (0.4, 0.5)))


if __name__ == "__main__":
    main()
