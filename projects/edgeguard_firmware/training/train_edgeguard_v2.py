#!/usr/bin/env python3
"""Fine-tune EdgeGuard with stronger augmentation; keep the epoch with the best
board-val F1 (edgeguard_aidge_v2).

Same architecture, loss, decoder and evaluation as train_edgeguard.py (imported,
not changed). On top of its augmentation (zoom-out / 2x2 mosaic, horizontal flip,
contrast/brightness/gamma, noise) this adds, after it:
  - small shift and scale (+-8 px x, +-6 px y, x0.9..1.1 around the centre)
  - dark evening frames: gain x0.15..0.55, small black-level offset, more noise
  - blur (Gaussian, radius 0.4..1.4 px) and sensor noise (row noise + Gaussian)

Checkpoint: after each epoch the board val frames (bc_*) are decoded and scored
at the firmware threshold 0.5; the best F1 (ties: fewer false boxes) is kept in
best_board.weights.h5. val_loss is logged as before (history.csv), and each
epoch's scores go to board_f1.jsonl.

    ~/colibry-cnn-env/bin/python training/train_edgeguard_v2.py --dataset ~/edgeguard_data/board_cam_v1 \
        --out ~/edgeguard_data/runs/aidge_v2_float --epochs 16 --lr 3e-4 --init models/edgeguard_aidge_v1.weights.h5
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

BOARD_THR = 0.5
_base_augment = te.augment


def shift_scale(img, b, rng):
    s = rng.uniform(0.9, 1.1)
    dx, dy = rng.uniform(-8, 8), rng.uniform(-6, 6)
    # output pixel (x, y) <- input ((x - cx - dx) / s + cx, ...), cx/cy = image centre
    cx, cy = IMAGE_W / 2, IMAGE_H / 2
    a, c = 1 / s, cx - (cx + dx) / s
    e, f = 1 / s, cy - (cy + dy) / s
    fill = int(np.median(img))
    out = Image.fromarray(img.astype(np.uint8)).transform(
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
            continue                  # mostly pushed out of the frame: drop it
        nb.append(((x1c + x2c) / 2 / IMAGE_W, (y1c + y2c) / 2 / IMAGE_H,
                   (x2c - x1c) / IMAGE_W, (y2c - y1c) / IMAGE_H))
    return np.asarray(out, np.float32), np.asarray(nb, np.float32).reshape(-1, 4)


def augment_v2(img, boxes, pool, rng):
    img, b = _base_augment(img, boxes, pool, rng)
    img = img.astype(np.float32)
    if rng.random() < 0.5:
        img, b = shift_scale(img, b, rng)
    if rng.random() < 0.25:                        # dark evening frame
        img = img * rng.uniform(0.15, 0.55) + rng.uniform(0, 8)
        img = img + rng.normal(0, rng.uniform(1.5, 5), img.shape)
    if rng.random() < 0.25:                        # blur (focus / motion)
        img = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(rng.uniform(0.4, 1.4))), np.float32)
    if rng.random() < 0.3:                         # sensor noise: row offsets + Gaussian
        img = img + rng.normal(0, rng.uniform(0.5, 3), (IMAGE_H, 1)) + rng.normal(0, rng.uniform(1, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), b


class BoardF1(keras.callbacks.Callback):
    def __init__(self, x, gts, names, out):
        super().__init__()
        self.x, self.gts, self.names, self.out = x, gts, names, out
        self.board = [i for i, n in enumerate(names) if n.startswith("bc_")]
        self.best = (-1.0, 0.0)

    def scores(self):
        raw = self.model.predict(self.x.astype(np.float32)[..., None] / 255, batch_size=64, verbose=0)
        dets = [te.decode(r) for r in raw]
        rb = te.evaluate([dets[i] for i in self.board], [self.gts[i] for i in self.board], BOARD_THR)
        ra = te.evaluate(dets, self.gts, BOARD_THR)
        return rb, ra

    def on_epoch_end(self, epoch, logs=None):
        rb, ra = self.scores()
        key = (rb["f1"], -rb["fp_per_image"])
        rec = {"epoch": epoch + 1, "time": time.strftime("%H:%M:%S"), "val_loss": float((logs or {}).get("val_loss", 0)),
               "board": rb, "all": ra, "best": key > self.best}
        if key > self.best:
            self.best = key
            self.model.save_weights(str(self.out / "best_board.weights.h5"))
        with open(self.out / "board_f1.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch + 1}: board F1@0.5 {rb['f1']} fp/img {rb['fp_per_image']} | all F1 {ra['f1']}"
              f"{'  <- best' if rec['best'] else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--preview", type=int, default=0, help="only write N augmented samples to <out>/aug_preview")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tf.random.set_seed(0)
    te.augment = augment_v2          # Batches (train_edgeguard) calls te.augment

    xtr, btr = te.load_dir(args.dataset, "train")
    if args.preview:
        d = args.out / "aug_preview"
        d.mkdir(exist_ok=True)
        rng = np.random.default_rng(3)
        for k in range(args.preview):
            i = rng.integers(0, len(xtr))
            img, b = augment_v2(xtr[i], btr[i], lambda r: (xtr[j := r.integers(0, len(xtr))], btr[j]), rng)
            im = Image.fromarray(img).convert("RGB")
            from PIL import ImageDraw
            dr = ImageDraw.Draw(im)
            for cx, cy, w, h in b:
                dr.rectangle([(cx - w / 2) * IMAGE_W, (cy - h / 2) * IMAGE_H, (cx + w / 2) * IMAGE_W,
                              (cy + h / 2) * IMAGE_H], outline=(255, 0, 0))
            im.resize((IMAGE_W * 3, IMAGE_H * 3), Image.NEAREST).save(d / f"aug_{k:02d}.png")
        print(f"wrote {args.preview} samples to {d}")
        return

    xva, bva = te.load_dir(args.dataset, "val")
    names = [p.stem for p in sorted((args.dataset / "images" / "val").glob("*.png"))]
    print(f"train {len(xtr)} / val {len(xva)} ({sum(n.startswith('bc_') for n in names)} board)", flush=True)

    model = build_edgeguard_model(16, 32, 8, 5)
    model.load_weights(str(args.init))
    steps = max(math.ceil(len(xtr) / args.batch) * args.epochs, 1)
    sched = keras.optimizers.schedules.CosineDecay(args.lr, steps, alpha=0.02)
    model.compile(optimizer=keras.optimizers.Adam(sched), loss=te.detection_loss)

    cb = BoardF1(xva, bva, names, args.out)
    cb.set_model(model)
    rb, ra = cb.scores()             # starting point (the init weights)
    print(f"init: board F1@0.5 {rb['f1']} fp/img {rb['fp_per_image']} | all F1 {ra['f1']}", flush=True)
    with open(args.out / "board_f1.jsonl", "a") as f:
        f.write(json.dumps({"epoch": 0, "board": rb, "all": ra}) + "\n")

    model.fit(te.Batches(xtr, btr, args.batch, aug=True, seed=2),
              validation_data=te.Batches(xva, bva, args.batch, aug=False), epochs=args.epochs, verbose=2,
              callbacks=[cb, keras.callbacks.CSVLogger(str(args.out / "history.csv")),
                         keras.callbacks.ModelCheckpoint(str(args.out / "last.weights.h5"), save_weights_only=True)])
    model.load_weights(str(args.out / "best_board.weights.h5"))
    model.save(str(args.out / "edgeguard_detector.keras"))
    raw = model.predict(xva.astype(np.float32)[..., None] / 255, batch_size=64, verbose=0)
    dets = [te.decode(r) for r in raw]
    board = [i for i, n in enumerate(names) if n.startswith("bc_")]
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "best_board_f1": cb.best[0],
              "board_val": [te.evaluate([dets[i] for i in board], [bva[i] for i in board], t) for t in (0.4, 0.5, 0.6)],
              "all_val": [te.evaluate(dets, bva, t) for t in (0.4, 0.5, 0.6)]}
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
