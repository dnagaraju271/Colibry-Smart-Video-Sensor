#!/usr/bin/env python3
"""Replay the firmware background gate (eg_bg.c, Python copy tools/eg_bg.py)
on a recorded walk session, offline.

    python tools/bg_replay.py walk_sessions/20261204_143400
    python tools/bg_replay.py walk_sessions/20261204_143400 --sheet /tmp/s.png --set gate_ncc=70
    python tools/bg_replay.py --lamp walk_sessions/20261204_143400     # synthetic lamp on/off

A session holds the board's boxes for every frame (dets.jsonl) but camera
images only for the preview snapshots (frames/, about one per 6 board frames
at 8 fps). The gate therefore runs on the snapshot frames: the background is
learned from the first --learn snapshots (the room must be empty there), then
every snapshot's boxes are gated, and the background is slowly updated
outside the kept boxes, exactly like the firmware (one snapshot = one update;
durations are converted at the snapshot rate).

Report: boxes kept / dropped per phase kind. In 'empty', 'wait' and 'prep'
phases nobody should be in view, so every box there is false and a drop is
correct; in walk phases boxes on the walker must be kept. --sheet draws every
snapshot with kept boxes green, dropped red and the NCC (percent) of each box,
for checking by eye.

--uart summarises what the BOARD's gate decided (its EG_BG lines in
uart.jsonl, every frame) per phase, for sessions recorded with the gate
firmware.

--track replays the tracker (walk_report.py, board settings) on ALL board
frames with each box's gate decision taken from the nearest snapshot
(within --near frames, same box by IoU >= 50 %); boxes without a decision are
kept. That is an approximation of the board with the gate (the board decides
on every frame).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eg_bg  # noqa: E402
import walk_report as WR  # noqa: E402


def load_snapshots(session: Path):
    fr = [json.loads(ln) for ln in (session / "frames.jsonl").read_text().splitlines()]
    dets = {}
    for ln in (session / "dets.jsonl").read_text().splitlines():
        d = json.loads(ln)
        dets[d["frame"]] = d
    out = []
    for f in fr:
        p = session / "frames" / f["file"]
        if not p.exists():
            continue
        d = dets.get(f["board_frame"])
        boxes = [(b["x0"], b["y0"], b["x1"], b["y1"]) for b in d["boxes"]] if d else []
        out.append(dict(f, path=p, boxes=boxes, has_det=d is not None))
    return out


def phase_kinds(session: Path):
    kinds = {-1: "before"}
    for ln in (session / "phases.jsonl").read_text().splitlines():
        e = json.loads(ln)
        if e["event"] == "test_start":
            for i, s in enumerate(e["script"]):
                kinds[i] = s[2]
    return kinds


def lamp(img, k, period):
    """Synthetic illumination change: every 'period' snapshots the light
    toggles. 'on' = gain 1.5 + offset 20 for 2 snapshots, then the camera's
    auto-exposure brings it back halfway (gain 1.25 + 10)."""
    phase = (k // period) % 2
    if phase == 0:
        return img
    j = k % period
    g, o = (1.5, 20) if j < 2 else (1.25, 10)
    return np.clip(img.astype(np.float32) * g + o, 0, 255).astype(np.uint8)


def run(session, args, cfg):
    snaps = load_snapshots(session)
    kinds = phase_kinds(session)
    span = snaps[-1]["t"] - snaps[0]["t"]
    rate = max(1, round((len(snaps) - 1) / span)) if span > 0 else 1
    fc = eg_bg.frames_cfg(rate, boot_ms=0, learn_ms=args.learn * 1000 // rate, **cfg)
    fc["boot_frames"] = args.skip if args.skip else 1
    bg = eg_bg.Background(**fc)
    bg.calibrate() if not args.skip else None
    rows, per_kind = [], {}
    for k, s in enumerate(snaps):
        img = np.asarray(Image.open(s["path"]).convert("L"))
        if args.lamp:
            img = lamp(img, k, args.lamp)
        suppress = bg.frame(eg_bg.cells_of_image(img), s["boxes"])
        kept = bg.gate(s["boxes"])
        dec = bg.decisions
        bg.update(kept)          # replay has no tracks: protect the kept boxes
        kind = kinds.get(s["phase"], "?")
        st = per_kind.setdefault(kind, [0, 0, 0, 0])
        st[0] += 1
        st[1] += len(s["boxes"])
        st[2] += sum(1 for d in dec if d[2])
        st[3] += 1 if suppress else 0
        rows.append(dict(s, img=img, dec=dec, state=eg_bg.STATE_NAME[bg.state], event=bg.event,
                         cur=bg.cur.copy(), bg8=bg.bg8(),
                         chg=bg.changed_pct, g=bg.g_ncc, kind=kind, suppress=suppress))
    return rows, per_kind, fc, rate


def sheet(rows, path, cols=8):
    n = len(rows)
    im = Image.new("RGB", (cols * 162, ((n + cols - 1) // cols) * 134), (40, 40, 40))
    for i, r in enumerate(rows):
        t = Image.fromarray(r["img"]).convert("RGB")
        d = ImageDraw.Draw(t)
        for b, ncc, drop in r["dec"]:
            col = (255, 60, 60) if drop else (60, 255, 60)
            d.rectangle([b[0], b[1], b[2] - 1, b[3] - 1], outline=col)
            d.text((b[0] + 1, b[1] + 1), "-" if ncc is None else str(ncc),
                   fill=col)
        tag = f"{r['board_frame']} p{r['phase']} {r['state']}"
        if r["event"]:
            tag += " " + r["event"].upper()
        d.rectangle([0, 109, 159, 119], fill=(0, 0, 0))
        d.text((1, 109), f"{tag} c{r['chg']} g{r['g']}", fill=(255, 255, 0))
        im.paste(t, ((i % cols) * 162, (i // cols) * 134))
    im.save(path)


def track_replay(session, rows, near, fps):
    import bisect
    phases, frames = WR.load(session)
    frames.sort(key=lambda f: f["t"])
    board = WR.at_fps(WR.BOARD, fps)
    snap = {r["board_frame"]: r for r in rows}
    keys = sorted(snap)
    gated = []
    for f in frames:
        i = bisect.bisect_left(keys, f["frame"])
        cand = [keys[j] for j in (i - 1, i) if 0 <= j < len(keys) and abs(keys[j] - f["frame"]) <= near]
        boxes = []
        no_new = any(snap[kf]["suppress"] for kf in cand)    # light hold: no new tracks
        for b in f["boxes"]:
            box = (b["x0"], b["y0"], b["x1"], b["y1"])
            drop = False
            for kf in cand:
                r = snap[kf]
                for db, _, dd in r["dec"]:
                    if dd and WR.iou_pct(box, db) >= 50:
                        drop = True
            if not drop:
                boxes.append(b)
        gated.append(dict(f, boxes=boxes, dets=len(boxes), no_new=no_new))
    r0 = WR.replay(frames, board)
    r1 = WR.replay(gated, board)
    WR.report(phases, frames, [c[0] for c in r0], [c[1] for c in r0], [c[2] for c in r0],
              "REPLAY board settings, no background gate")
    WR.report(phases, gated, [c[0] for c in r1], [c[1] for c in r1], [c[2] for c in r1],
              f"REPLAY board settings + background gate (decisions from snapshots within {near} frames)")
    for name, r in (("without gate", r0), ("with gate", r1)):
        vis = sum(1 for c in r if c[2] > 0)
        print(f"  {name}: frames with visible>0: {vis} of {len(r)}")


def uart_summary(session: Path):
    """Board gate decisions per phase from the EG_BG lines of uart.jsonl."""
    from eg_uart import parse_bg
    phases, _ = WR.load(session)
    lines = [json.loads(ln) for ln in (session / "uart.jsonl").read_text().splitlines()]
    bgs = [(d["t"], parse_bg(d["line"])) for d in lines]
    bgs = [(t, b) for t, b in bgs if b]
    if not bgs:
        print("no EG_BG lines in uart.jsonl (firmware without the background gate?)")
        return

    def phase_of(t):
        for i, ph in enumerate(phases):
            if ph["t"] <= t < ph["t_end"]:
                return i
        return -1
    rows = {}
    for t, b in bgs:
        r = rows.setdefault(phase_of(t), dict(lines=0, kept=0, drop=0, held=0, events=[]))
        r["lines"] += 1
        r["kept"] += sum(1 for x in b["boxes"] if not x[5])
        r["drop"] += sum(1 for x in b["boxes"] if x[5] and x[4] != 255)
        r["held"] += sum(1 for x in b["boxes"] if x[5] and x[4] == 255)
        if b["event"]:
            r["events"].append(f"{b['event']}@{b['frame']}")
    print(f"{'#':>3} {'phase':<34}{'EG_BG':>6}{'kept':>6}{'dropped':>8}{'held':>6}  events")
    for i in sorted(rows):
        name = "outside the test" if i < 0 else phases[i]["prompt"][:33]
        r = rows[i]
        print(f"{i:>3} {name:<34}{r['lines']:>6}{r['kept']:>6}{r['drop']:>8}{r['held']:>6}  {' '.join(r['events'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--set", default="", help="k=v,... gate settings (keys: " + ", ".join(eg_bg.DEFAULTS) + ")")
    ap.add_argument("--learn", type=int, default=3, help="snapshots averaged for the background")
    ap.add_argument("--skip", type=int, default=0, help="snapshots before learning starts (person leaving)")
    ap.add_argument("--sheet", type=Path, help="write a contact sheet PNG")
    ap.add_argument("--lamp", type=int, default=0, help="toggle a synthetic lamp every N snapshots")
    ap.add_argument("--track", action="store_true", help="tracker replay with the gate decisions")
    ap.add_argument("--near", type=int, default=3, help="--track: frames a snapshot decision reaches")
    ap.add_argument("--list", action="store_true", help="print every snapshot's decisions")
    ap.add_argument("--uart", action="store_true", help="summarise the board's own EG_BG decisions")
    args = ap.parse_args()
    if args.uart:
        uart_summary(args.session)
        return
    cfg = {}
    for kv in filter(None, args.set.split(",")):
        k, v = kv.split("=")
        if k not in eg_bg.DEFAULTS and k not in ("tau_ms", "hold_ms"):
            sys.exit(f"unknown key {k}")
        cfg[k] = int(v)
    rows, per_kind, fc, rate = run(args.session, args, cfg)
    print(f"{args.session}: {len(rows)} snapshots, ~{rate}/s; gate settings "
          + ", ".join(f"{k}={v}" for k, v in fc.items()))
    print(f"{'phase kind':<10}{'snaps':>7}{'boxes':>7}{'dropped':>9}{'held':>6}   (empty/wait/prep/before: drops are correct)")
    for k, (n, b, d, h) in sorted(per_kind.items()):
        print(f"{k:<10}{n:>7}{b:>7}{d:>9}{h:>6}")
    ev = [(r["board_frame"], r["event"]) for r in rows if r["event"]]
    print("events:", ev)
    if args.list:
        for r in rows:
            if r["dec"] or r["event"]:
                print(r["board_frame"], r["kind"], r["state"], f"chg={r['chg']} g={r['g']}",
                      [(b, n, "D" if d else "K") for b, n, d in r["dec"]])
    if args.sheet:
        sheet(rows, args.sheet)
        print("sheet:", args.sheet)
    if args.track:
        track_replay(args.session, rows, args.near, WR.session_fps(args.session))


if __name__ == "__main__":
    main()
