#!/usr/bin/env python3
"""Mine negative (no person) frames from walk-test sessions into the dataset.

A session frame (walk_sessions/<s>/frames/*.png, frames.jsonl) is taken when
  - its phase is one where nobody should be in view: kind "empty"
    ("STAND OUT OF VIEW", final check) or "wait" ("WAIT ..., out of view"),
  - it is at least --start-margin s after the phase began and --end-margin s
    before the next phase (the walker may still be leaving / already entering),
  - the board saw no person around it: every 'F' result within +-WINDOW board
    frames (dets.jsonl) has visible=0 (no confirmed, moving track) and at
    least one result exists there,
  - it is not a near-duplicate: mean absolute difference >= --min-change grey
    levels to every frame already in dataset/board_cam/negative/ and to every
    frame kept before it (live_web.py's recorder uses the same 2.0 against the
    previous frame only).
Visual review (dataset/board_cam/negative_review.json, --review): "rejected"
frames (a person seen by eye; the board's tracker missed people standing at
the frame edge) are not copied but still count for deduplication, so no
unreviewed look-alike replaces them; "extra" lists reviewed frames from
outside the sessions (e.g. ~/eg_frames), copied after the same dedupe check
with board_frame null. ALWAYS look at new candidates before copying
(--dry-run --list, then a contact sheet) and extend the review file.
Copied as board_<YYYYmmdd_HHMMSS_mmm>_<board frame>.png plus a .json like the
recorder's: {"board_frame", "boxes" (the board's detections on that frame:
false positives = hard negatives), "complete", "source", "phase"}.

    python3 tools/mine_negatives.py --dry-run     # report only
    python3 tools/mine_negatives.py               # copy
    python3 tools/mine_negatives.py --rejected-to-person   # also copy the review's
        rejected frames (person at the frame edge, missed by the board) into
        dataset/board_cam/person/ for labelling
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NEG = ROOT / "dataset" / "board_cam" / "negative"
REVIEW = ROOT / "dataset" / "board_cam" / "negative_review.json"
PERSON = ROOT / "dataset" / "board_cam" / "person"
KINDS = ("empty", "wait")
WINDOW = 4


def load_jsonl(p):
    out = []
    for line in open(p, errors="replace"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def phase_spans(phases):
    ev = [p for p in phases if p.get("event") == "phase"]
    ends = [p for p in phases if p.get("event") in ("test_done", "test_aborted", "test_end")]
    spans = {}
    for i, p in enumerate(ev):
        end = ev[i + 1]["t"] if i + 1 < len(ev) else (ends[0]["t"] if ends else p["t"] + p["seconds"])
        spans[p["index"]] = (p["kind"], p["prompt"], p["t"], min(end, p["t"] + p["seconds"]))
    return spans


def save(dst_dir, src, f, bf, det, prompt, note=None):
    t = f["t"]
    ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(t)) + f"_{int(t * 1000) % 1000:03d}"
    dst = dst_dir / f"board_{ts}_{bf:06d}.png"
    if dst.exists():
        return 0
    shutil.copy2(src, dst)
    meta = {"board_frame": bf, "boxes": det["boxes"] if det else [],
            "complete": det.get("complete", True) if det else True,
            "source": str(src.relative_to(ROOT)), "phase": prompt}
    if note:
        meta["note"] = note
    dst.with_suffix(".json").write_text(json.dumps(meta))
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-change", type=float, default=2.0)
    ap.add_argument("--start-margin", type=float, default=2.0)
    ap.add_argument("--end-margin", type=float, default=1.0)
    ap.add_argument("--list", type=Path, help="write the kept source paths to this file")
    ap.add_argument("--review", type=Path, default=REVIEW)
    ap.add_argument("--rejected-to-person", action="store_true",
                    help="copy the review's rejected frames into dataset/board_cam/person/")
    args = ap.parse_args()
    review = json.loads(args.review.read_text()) if args.review.exists() else {}
    rejected = set(review.get("rejected", []))
    n_rejected = 0
    to_person = []

    kept = [np.asarray(Image.open(p), dtype=np.int16) for p in sorted(NEG.glob("*.png"))]
    n_existing = len(kept)
    stats = {}
    picked = []
    for sdir in sorted((ROOT / "walk_sessions").iterdir()):
        if not (sdir / "frames.jsonl").exists():
            continue
        spans = phase_spans(load_jsonl(sdir / "phases.jsonl"))
        dets = {d["frame"]: d for d in load_jsonl(sdir / "dets.jsonl") if "frame" in d}
        st = stats.setdefault(sdir.name, dict(candidates=0, margin=0, board_person=0, no_board=0,
                                              duplicate=0, kept=0))
        for f in load_jsonl(sdir / "frames.jsonl"):
            sp = spans.get(f.get("phase"))
            if sp is None or sp[0] not in KINDS:
                continue
            st["candidates"] += 1
            kind, prompt, t0, t1 = sp
            if f["t"] - t0 < args.start_margin or t1 - f["t"] < args.end_margin:
                st["margin"] += 1
                continue
            bf = f.get("board_frame")
            near = [dets[k] for k in range(bf - WINDOW, bf + WINDOW + 1) if k in dets] if bf is not None else []
            if not near:
                st["no_board"] += 1
                continue
            if any(d.get("visible", 0) > 0 for d in near):
                st["board_person"] += 1
                continue
            src = sdir / "frames" / f["file"]
            img = np.asarray(Image.open(src), dtype=np.int16)
            if kept and min(float(np.abs(img - k).mean()) for k in kept) < args.min_change:
                st["duplicate"] += 1
                continue
            kept.append(img)
            if str(src.relative_to(ROOT)) in rejected:
                st["rejected_review"] = st.get("rejected_review", 0) + 1
                n_rejected += 1
                to_person.append((src, f, bf, dets.get(bf), prompt))
                continue
            st["kept"] += 1
            picked.append((src, f, bf, dets.get(bf), prompt))

    extra = []
    for e in review.get("extra", []):
        src = Path(e).expanduser()
        img = np.asarray(Image.open(src), dtype=np.int16)
        if kept and min(float(np.abs(img - k).mean()) for k in kept) < args.min_change:
            print(f"extra {src.name}: duplicate")
            continue
        kept.append(img)
        extra.append(src)

    for s, st in stats.items():
        print(f"{s}: " + " ".join(f"{k}={v}" for k, v in st.items()))
    print(f"existing negatives: {n_existing}, rejected in review: {n_rejected}, "
          f"new from sessions: {len(picked)}, new extra: {len(extra)}")
    if args.list:
        args.list.write_text("\n".join(str(p[0]) for p in picked) + "\n")
    if args.dry_run:
        return
    NEG.mkdir(parents=True, exist_ok=True)
    for p in picked:
        save(NEG, *p)
    for src in extra:
        stem = src.stem.split("_")         # board_YYYYmmdd_HHMMSS_NNNNN
        dst = NEG / f"board_{stem[1]}_{stem[2]}_000_x{stem[3]}.png"
        if dst.exists():
            continue
        shutil.copy2(src, dst)
        dst.with_suffix(".json").write_text(json.dumps({
            "board_frame": None, "boxes": [], "complete": True,
            "source": str(src), "phase": "extra (reviewed, no board detections logged)"}))
    print(f"copied {len(picked) + len(extra)} into {NEG.relative_to(ROOT)} (existing files skipped)")
    if args.rejected_to_person:
        n = sum(save(PERSON, *p, note="person at the frame edge during an 'out of view' phase, "
                     "missed by the board's tracker (negative_review.json rejected); "
                     "boxes = board detections, NOT a person label: label it")
                for p in to_person)
        print(f"copied {n} of {len(to_person)} rejected frames into {PERSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
