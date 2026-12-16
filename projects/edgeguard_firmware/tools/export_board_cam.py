#!/usr/bin/env python3
"""Export dataset/board_cam/ to the layout training/train_edgeguard.py reads.

    <out>/images/{train,val}/<name>.png   160x120 grayscale (copied unchanged)
    <out>/labels/{train,val}/<name>.txt   one "0 cx cy w h" line per person,
                                          normalized to the 160x120 frame; empty
                                          file = no person (negative frame)
    <out>/manifest.json                   counts, split, skipped frames

Same input as the current model: the board frames ARE the model's input
(160x120 L, saved by live_web.py from the stream); train_edgeguard.py does the
/255 scaling and augmentation itself. Nothing in dataset/ is modified.

Rules:
- person/: only frames with "labelled": true; "exclude": true frames are
  skipped (only a sliver of a person visible). Unlabelled frames stop the
  export unless --allow-unlabelled (then they are skipped and listed).
- negative/: every frame is empty. Its "boxes" are board false positives and
  are ignored. "exclude": true is honoured here too.
- Train/val split by time chunk, not by frame: neighbouring frames are
  near-duplicates, a frame split would leak them into val. Frames (person and
  negative together) are cut into chunks of --chunk-s seconds (a new chunk
  also starts at any gap > --chunk-s). Whole chunks go to val (fixed seed),
  stratified: about --val-frac of the person frames AND of the empty frames.
  At every train/val chunk boundary a gap of --guard-s (default 2 s) is left:
  train frames closer than that to a val frame are dropped, so no train frame
  is a near-duplicate of a val frame. The smallest train-val time distance is
  checked and written to manifest.json. Whole recording sessions are too coarse: on 2026-12-10
  one session held 388 of the 398 person frames.
- --base DIR adds an existing dataset in the same layout (e.g. the COCO set
  ~/edgeguard_data/processed) by hard links, so one --dataset holds both.
  Board files get the prefix "bc_" so names never clash.
- --repeat N writes each board TRAIN frame N times (bc_r<k>_...), to give the
  few board frames more weight next to 4000 COCO images. Val is never repeated.

    python3 tools/export_board_cam.py --out ~/edgeguard_data/board_cam_v1 \\
        --base ~/edgeguard_data/processed --repeat 3
    python training/train_edgeguard.py --dataset ~/edgeguard_data/board_cam_v1 ...
"""
import argparse
import json
import os
import bisect
import random
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "board_cam"
W, H = 160, 120
NAME_RE = re.compile(r"^board_(\d{8})_(\d{6})_(\d{3})_(\w+)$")


def frame_time(name):
    m = NAME_RE.match(name)
    if not m:
        return None
    d, t, ms, _ = m.groups()
    return datetime.strptime(d + t, "%Y%m%d%H%M%S").timestamp() + int(ms) / 1000


def yolo_lines(boxes):
    out = []
    for b in boxes:
        x0, x1 = sorted((float(b["x0"]), float(b["x1"])))
        y0, y1 = sorted((float(b["y0"]), float(b["y1"])))
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(W - 1.0, x1), min(H - 1.0, y1)
        w, h = x1 - x0, y1 - y0
        if w < 2 or h < 2:
            raise ValueError(f"box too small: {b}")
        out.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {w / W:.6f} {h / H:.6f}")
    return out


def collect(allow_unlabelled):
    frames, skipped = [], {"excluded": [], "unlabelled": [], "bad": []}
    for cls in ("person", "negative"):
        for js in sorted((DATASET / cls).glob("*.json")):
            name, png = js.stem, js.with_suffix(".png")
            try:
                m = json.loads(js.read_text())
                if not png.exists():
                    raise ValueError("no .png")
                im = Image.open(png)
                if im.size != (W, H) or im.mode != "L":
                    raise ValueError(f"image {im.size} {im.mode}, want {(W, H)} L")
                t = frame_time(name)
                if t is None:
                    raise ValueError("name does not carry a time")
            except (OSError, ValueError) as e:
                skipped["bad"].append(f"{cls}/{name}: {e}")
                continue
            if m.get("exclude"):
                skipped["excluded"].append(f"{cls}/{name}")
                continue
            if cls == "person":
                if not m.get("labelled"):
                    skipped["unlabelled"].append(f"{cls}/{name}")
                    continue
                try:
                    lines = yolo_lines(m.get("boxes", []))
                except (KeyError, ValueError) as e:
                    skipped["bad"].append(f"{cls}/{name}: {e}")
                    continue
            else:
                lines = []                       # negative: board boxes ignored
            frames.append({"cls": cls, "name": name, "png": png, "t": t, "lines": lines})
    if skipped["unlabelled"] and not allow_unlabelled:
        sys.exit(f"{len(skipped['unlabelled'])} person frames are not labelled (first: "
                 f"{skipped['unlabelled'][:5]}). Label them or pass --allow-unlabelled.")
    if skipped["bad"]:
        sys.exit("bad frames:\n  " + "\n  ".join(skipped["bad"]))
    return frames, skipped


def chunks(frames, chunk_s):
    frames = sorted(frames, key=lambda f: f["t"])
    groups, cur = [], []
    for f in frames:
        if cur and (f["t"] - cur[-1]["t"] > chunk_s or f["t"] - cur[0]["t"] >= chunk_s):
            groups.append(cur)
            cur = []
        cur.append(f)
    if cur:
        groups.append(cur)
    return groups


def pick_val(groups, frac, seed):
    """Whole chunks, shuffled, taken while they bring a class that is still
    short of frac x its total, without overshooting either class by > 50 %."""
    n_p = sum(bool(f["lines"]) for g in groups for f in g)
    n_e = sum(not f["lines"] for g in groups for f in g)
    tp, te = frac * n_p, frac * n_e
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    val, vp, ve = set(), 0, 0
    for gi in order:
        p = sum(bool(f["lines"]) for f in groups[gi])
        e = len(groups[gi]) - p
        helps = (p and vp < tp) or (e and ve < te)
        over = (p and vp + p > 1.5 * tp + 1) or (e and ve + e > 1.5 * te + 1)
        if helps and not over:
            val.add(gi)
            vp, ve = vp + p, ve + e
        if vp >= tp and ve >= te:
            break
    return val


def place(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="new, empty output folder")
    ap.add_argument("--base", type=Path, default=None, help="dataset to merge in (images/, labels/ layout)")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--chunk-s", type=float, default=30.0, help="split unit: chunk length in s")
    ap.add_argument("--guard-s", type=float, default=2.0,
                    help="gap left at each train/val boundary: train frames closer than this to a val frame are dropped")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1, help="write each board train frame N times")
    ap.add_argument("--allow-unlabelled", action="store_true")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty: choose a new folder")

    frames, skipped = collect(args.allow_unlabelled)
    groups = chunks(frames, args.chunk_s)
    val_ids = pick_val(groups, args.val_frac, args.seed)
    val_times = sorted(f["t"] for gi in val_ids for f in groups[gi])

    def near_val(t):
        i = bisect.bisect_left(val_times, t)
        return any(0 <= j < len(val_times) and abs(val_times[j] - t) < args.guard_s for j in (i - 1, i))
    guard_dropped = []

    for split in ("train", "val"):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {s: {"person_frames": 0, "empty_frames": 0, "boxes": 0, "files": 0} for s in ("train", "val")}
    session_info = []
    for gi, g in enumerate(groups):
        split = "val" if gi in val_ids else "train"
        session_info.append({"split": split, "frames": len(g),
                             "start": datetime.fromtimestamp(g[0]["t"]).strftime("%Y-%m-%d %H:%M:%S"),
                             "end": datetime.fromtimestamp(g[-1]["t"]).strftime("%Y-%m-%d %H:%M:%S"),
                             "person": sum(bool(f["lines"]) for f in g),
                             "empty": sum(not f["lines"] for f in g)})
        reps = args.repeat if split == "train" else 1
        for f in g:
            if split == "train" and near_val(f["t"]):
                guard_dropped.append(f"{f['cls']}/{f['name']}")
                continue
            st = stats[split]
            st["person_frames" if f["lines"] else "empty_frames"] += 1
            st["boxes"] += len(f["lines"])
            for r in range(reps):
                stem = f"bc_{f['name']}" if reps == 1 else f"bc_r{r}_{f['name']}"
                place(f["png"], args.out / "images" / split / f"{stem}.png")
                (args.out / "labels" / split / f"{stem}.txt").write_text(
                    "\n".join(f["lines"]) + ("\n" if f["lines"] else ""))
                st["files"] += 1

    # Check the gap: the closest train frame to any val frame
    train_times = sorted(f["t"] for gi, g in enumerate(groups) if gi not in val_ids for f in g
                         if not near_val(f["t"]))
    min_gap = None
    for t in train_times:
        i = bisect.bisect_left(val_times, t)
        for j in (i - 1, i):
            if 0 <= j < len(val_times):
                d = abs(val_times[j] - t)
                min_gap = d if min_gap is None else min(min_gap, d)
    if min_gap is not None and min_gap < args.guard_s:
        sys.exit(f"internal error: train frame {min_gap:.2f} s from a val frame (< {args.guard_s} s)")

    base = {}
    if args.base:
        for split in ("train", "val"):
            n = 0
            for p in sorted((args.base / "images" / split).glob("*.png")):
                lab = args.base / "labels" / split / f"{p.stem}.txt"
                if not lab.exists() or p.stem.startswith("bc_"):
                    continue
                place(p, args.out / "images" / split / p.name)
                place(lab, args.out / "labels" / split / lab.name)
                n += 1
            base[split] = n

    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": str(DATASET), "args": {k: str(v) for k, v in vars(args).items()},
        "board_cam": stats, "base_files": base,
        "skipped": {k: v for k, v in skipped.items()} | {"guard": guard_dropped},
        "chunks": session_info,
        "min_train_val_gap_s": None if min_gap is None else round(min_gap, 3),
        "rules": "person: labelled, not excluded; negative: all empty, board boxes ignored; "
                 f"split by {args.chunk_s:.0f} s chunk, stratified, {args.guard_s:.0f} s guard",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    tot = {k: stats["train"][k] + stats["val"][k] for k in ("person_frames", "empty_frames", "boxes")}
    print(f"board_cam: {tot['person_frames']} person frames ({tot['boxes']} boxes), "
          f"{tot['empty_frames']} empty; excluded {len(skipped['excluded'])}, "
          f"unlabelled skipped {len(skipped['unlabelled'])}, dropped by the split guard {len(guard_dropped)}")
    for s in ("train", "val"):
        print(f"  {s}: {stats[s]['person_frames']} person + {stats[s]['empty_frames']} empty frames "
              f"-> {stats[s]['files']} files" + (f", + {base.get(s, 0)} base" if args.base else ""))
    print(f"  {len(groups)} chunks of <= {args.chunk_s:.0f} s, {len(val_ids)} in val; "
          f"smallest train-val gap {min_gap:.2f} s (>= {args.guard_s:.0f} s) -> {args.out}")


if __name__ == "__main__":
    main()
