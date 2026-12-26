#!/usr/bin/env python3
"""edgeguard_aidge_v3: same architecture as v1/v2 (16,133 parameters), fine-tuned
from aidge_v2 with stronger augmentation and more epochs (2026-12-20).

Augmentation, on top of train_edgeguard.augment (zoom-out / mosaic, flip,
contrast/brightness/gamma, noise), stronger than v2:
  - shift/scale: p 0.7 (v2 0.5), +-16/+-10 px (v2 +-8/+-6), x0.8..1.25 (v2 0.9..1.1)
  - extra photometric: p 0.5, contrast x0.5..1.5, brightness +-35, gamma 0.6..1.7
  - dark evening frames: p 0.3 (v2 0.25), gain x0.12..0.6
  - blur: p 0.35 (v2 0.25), radius 0.4..2.0 px (v2 1.4)
  - sensor noise: p 0.4 (v2 0.3), row noise up to 4, Gaussian up to 7
Horizontal flip comes from the base augmentation (p 0.5).

Epoch selection: ONLY the board frames listed as "val" in models/board_test_split.json
(the 93 "test" frames are never seen here). After every epoch the weights are saved
(epoch_NN.weights.h5) and the val F1 at 0.5 is logged (select_f1.jsonl); the final
choice is made later on the int8 Aidge model, still on val only.

    ~/colibry-cnn-env/bin/python training/train_edgeguard_v3.py --dataset ~/edgeguard_data/board_cam_v1 \
        --split models/board_test_split.json --out ~/edgeguard_data/runs/aidge_v3_float \
        --epochs 24 --lr 2e-4 --init models/edgeguard_aidge_v2.weights.h5
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tf_keras as keras
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_edgeguard as te  # noqa: E402
from edgeguard_model import build_edgeguard_model, IMAGE_W, IMAGE_H  # noqa: E402

_base_augment = te.augment


def shift_scale(img, b, rng, smin=0.8, smax=1.25, dxm=16, dym=10):
    s = rng.uniform(smin, smax)
    dx, dy = rng.uniform(-dxm, dxm), rng.uniform(-dym, dym)
    cx, cy = IMAGE_W / 2, IMAGE_H / 2
    a, c = 1 / s, cx - (cx + dx) / s
    e, f = 1 / s, cy - (cy + dy) / s
    fill = int(np.median(img))
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).transform(
        (IMAGE_W, IMAGE_H), Image.AFFINE, (a, 0, c, 0, e, f), resample=Image.BILINEAR, fillcolor=fill)
    nb = []
    for bx, by, bw, bh in b:
        x1 = ((bx - bw / 2) * IMAGE_W - cx) * s + cx + dx
        x2 = ((bx + bw / 2) * IMAGE_W - cx) * s + cx + dx
        y1 = ((by - bh / 2) * IMAGE_H - cy) * s + cy + dy
        y2 = ((by + bh / 2) * IMAGE_H - cy) * s + cy + dy
        area = (x2 - x1) * (y2 - y1)
        x1c, x2c = max(x1, 0), min(x2, IMAGE_W)
        y1c, y2c = max(y1, 0), min(y2, IMAGE_H)
        if x2c <= x1c or y2c <= y1c or (x2c - x1c) * (y2c - y1c) < 0.6 * area:
            continue
        nb.append(((x1c + x2c) / 2 / IMAGE_W, (y1c + y2c) / 2 / IMAGE_H,
                   (x2c - x1c) / IMAGE_W, (y2c - y1c) / IMAGE_H))
    return np.asarray(out, np.float32), np.asarray(nb, np.float32).reshape(-1, 4)


def augment_v3(img, boxes, pool, rng):
    img, b = _base_augment(img, boxes, pool, rng)
    img = img.astype(np.float32)
    if rng.random() < 0.7:
        img, b = shift_scale(img, b, rng)
    if rng.random() < 0.5:                         # extra contrast / brightness / gamma
        img = (img - 128) * rng.uniform(0.5, 1.5) + 128 + rng.uniform(-35, 35)
        img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** rng.uniform(0.6, 1.7)
    if rng.random() < 0.3:                         # dark evening frame
        img = img * rng.uniform(0.12, 0.6) + rng.uniform(0, 8)
        img = img + rng.normal(0, rng.uniform(1.5, 5), img.shape)
    if rng.random() < 0.35:                        # blur (focus / motion)
        img = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(rng.uniform(0.4, 2.0))), np.float32)
    if rng.random() < 0.4:                         # sensor noise: row offsets + Gaussian
        img = img + rng.normal(0, rng.uniform(0.5, 4), (IMAGE_H, 1)) + rng.normal(0, rng.uniform(1, 7), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), b


class SelectF1(keras.callbacks.Callback):
    """Val-only scores per epoch + weights of every epoch."""
    def __init__(self, x, gts, out):
        super().__init__()
        self.x, self.gts, self.out = x, gts, out

    def scores(self):
        raw = self.model.predict(self.x.astype(np.float32)[..., None] / 255, batch_size=64, verbose=0)
        dets = [te.decode(r) for r in raw]
        return {t: te.evaluate(dets, self.gts, t) for t in (0.4, 0.5)}

    def on_epoch_end(self, epoch, logs=None):
        r = self.scores()
        self.model.save_weights(str(self.out / f"epoch_{epoch + 1:02d}.weights.h5"))
        rec = {"epoch": epoch + 1, "time": time.strftime("%H:%M:%S"),
               "val_loss": float((logs or {}).get("val_loss", 0)), "val": {str(k): v for k, v in r.items()}}
        with open(self.out / "select_f1.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch + 1}: val F1@0.5 {r[0.5]['f1']} fp/img {r[0.5]['fp_per_image']} "
              f"| F1@0.4 {r[0.4]['f1']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--preview", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tf.random.set_seed(0)
    te.augment = augment_v3

    xtr, btr = te.load_dir(args.dataset, "train")
    if args.preview:
        from PIL import ImageDraw
        d = args.out / "aug_preview"
        d.mkdir(exist_ok=True)
        rng = np.random.default_rng(3)
        for k in range(args.preview):
            i = rng.integers(0, len(xtr))
            img, b = augment_v3(xtr[i], btr[i], lambda r: (xtr[j := r.integers(0, len(xtr))], btr[j]), rng)
            im = Image.fromarray(img).convert("RGB")
            dr = ImageDraw.Draw(im)
            for cx, cy, w, h in b:
                dr.rectangle([(cx - w / 2) * IMAGE_W, (cy - h / 2) * IMAGE_H, (cx + w / 2) * IMAGE_W,
                              (cy + h / 2) * IMAGE_H], outline=(255, 0, 0))
            im.resize((IMAGE_W * 3, IMAGE_H * 3), Image.NEAREST).save(d / f"aug_{k:02d}.png")
        print(f"wrote {args.preview} samples to {d}")
        return

    split = json.loads(args.split.read_text())
    sel = sorted(split["val"])
    assert not set(sel) & set(split["test"])
    xva, bva = te.load_dir(args.dataset, "val")
    names = [p.stem for p in sorted((args.dataset / "images" / "val").glob("*.png"))]
    idx = [names.index(n) for n in sel]
    xs, bs = xva[idx], [bva[i] for i in idx]
    print(f"train {len(xtr)} / val_loss on {len(xva)} (COCO + board) / epoch selection on {len(sel)} board val "
          f"frames (test: {len(split['test'])} frames, never used here)", flush=True)

    model = build_edgeguard_model(16, 32, 8, 5)
    model.load_weights(str(args.init))
    steps = max(math.ceil(len(xtr) / args.batch) * args.epochs, 1)
    sched = keras.optimizers.schedules.CosineDecay(args.lr, steps, alpha=0.02)
    model.compile(optimizer=keras.optimizers.Adam(sched), loss=te.detection_loss)

    cb = SelectF1(xs, bs, args.out)
    cb.set_model(model)
    r0 = cb.scores()
    print(f"init: val F1@0.5 {r0[0.5]['f1']} fp/img {r0[0.5]['fp_per_image']}", flush=True)
    with open(args.out / "select_f1.jsonl", "a") as f:
        f.write(json.dumps({"epoch": 0, "val": {str(k): v for k, v in r0.items()}}) + "\n")
    # val_loss: COCO val + ALL board val frames would include test frames -> COCO val only
    coco = [i for i, n in enumerate(names) if not n.startswith("bc_")]
    model.fit(te.Batches(xtr, btr, args.batch, aug=True, seed=5),
              validation_data=te.Batches(xva[coco], [bva[i] for i in coco], args.batch, aug=False),
              epochs=args.epochs, verbose=2,
              callbacks=[cb, keras.callbacks.CSVLogger(str(args.out / "history.csv"))])
    (args.out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))


if __name__ == "__main__":
    main()
