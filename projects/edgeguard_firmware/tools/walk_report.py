#!/usr/bin/env python3
"""Per-phase report of a walk test recorded by tools/live_web.py.

    python tools/walk_report.py walk_sessions/<time>
    python tools/walk_report.py walk_sessions/<time> --replay match_dist=60,max_missed=4,score=60

Without --replay the numbers are what the board printed (detections and the
in/out counters from its 'F' lines). With --replay the board's logged boxes are
run again through a Python copy of the firmware tracker (update_tracks in
edgeguard_postproc.c) with the given parameters, so tracking settings can be
tuned against the walk test without reflashing. Replaying with the board's own
settings must reproduce the board's counts: that is checked and printed.

Replay limits: boxes come after the board's score threshold (0.50) and NMS, so
'score' can only be raised, and a box line lost to UART corruption is missing
from the replay (such frames are counted as 'incomplete').
"""
import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Settings of the current firmware (app_config.h). For a session recorded with
# the older firmware (no static filter, containment 70) pass
#   --board static_frames=0,contain=70
BOARD = dict(score=50, match_iou=20, match_dist=30, min_hits=2, max_missed=3,
             line=80, hyst=6, min_h=12, contain=55, static_frames=10, static_px=3,
             max_w=0, size_gate=0)
# Replay-only experiments (not in the firmware yet): max_w drops boxes wider than
# max_w px (0 = off); size_gate refuses a track match whose box width or height
# changes by more than size_gate/10 times (e.g. 20 = 2x; 0 = off).
MAX_TRACKS = 16


def cdiv(a, b):
    """C integer division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def iou_pct(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0
    inter = (ix1 - ix0) * (iy1 - iy0)
    uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return 0 if uni <= 0 else (inter * 100) // uni


@dataclass
class Track:
    id: int
    box: tuple
    cx: int = 0
    cy: int = 0
    vx: int = 0
    vy: int = 0
    hits: int = 1
    missed: int = 0
    side: int = 0
    ax: int = 0
    ay: int = 0
    still: int = 0
    is_static: bool = False

    def set_box(self, b):
        self.box = b
        self.cx, self.cy = cdiv(b[0] + b[2], 2), cdiv(b[1] + b[3], 2)


@dataclass
class Tracker:
    p: dict
    tracks: list = field(default_factory=lambda: [None] * MAX_TRACKS)
    next_id: int = 1
    count_in: int = 0
    count_out: int = 0
    frame: int = 0
    events: list = field(default_factory=list)   # side changes of confirmed tracks
    history: dict = field(default_factory=dict)  # track id -> [(frame, cx, cy, w, h)]

    def side_of(self, cx):
        if cx < self.p["line"] - self.p["hyst"]:
            return -1
        if cx > self.p["line"] + self.p["hyst"]:
            return 1
        return 0

    def size_jump(self, t, db):
        g = self.p["size_gate"]
        if not g:
            return False
        tw, th = max(t.box[2] - t.box[0], 1), max(t.box[3] - t.box[1], 1)
        dw, dh = max(db[2] - db[0], 1), max(db[3] - db[1], 1)
        return max(tw / dw, dw / tw, th / dh, dh / th) * 10 > g

    def predict(self, t):
        steps = t.missed + 1
        dx, dy = t.vx * steps, t.vy * steps
        b = t.box
        return t.cx + dx, t.cy + dy, (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)

    def step(self, dets):
        """dets: list of (x0, y0, x1, y1) sorted by score. Returns crossings (in, out)."""
        p = self.p
        max_d2 = p["match_dist"] ** 2
        det_used = [False] * len(dets)
        trk_used = [False] * MAX_TRACKS
        cin = cout = 0
        for d, db in enumerate(dets):
            dcx, dcy = cdiv(db[0] + db[2], 2), cdiv(db[1] + db[3], 2)
            best, best_iou, best_d2 = -1, 0, max_d2 + 1
            for ti, t in enumerate(self.tracks):
                if t is None or trk_used[ti]:
                    continue
                if self.size_jump(t, db):
                    continue
                _, _, pbox = self.predict(t)
                iou = iou_pct(db, pbox)
                if iou >= p["match_iou"] and iou > best_iou:
                    best, best_iou = ti, iou
            if best < 0:
                for ti, t in enumerate(self.tracks):
                    if t is None or trk_used[ti]:
                        continue
                    if self.size_jump(t, db):
                        continue
                    px, py, _ = self.predict(t)
                    d2 = (dcx - px) ** 2 + (dcy - py) ** 2
                    if d2 <= max_d2 and d2 < best_d2:
                        best, best_d2 = ti, d2
            if best >= 0:
                t = self.tracks[best]
                steps = t.missed + 1
                mvx, mvy = cdiv(dcx - t.cx, steps), cdiv(dcy - t.cy, steps)
                trk_used[best] = det_used[d] = True
                if t.hits <= 1:
                    t.vx, t.vy = mvx, mvy
                else:
                    t.vx, t.vy = cdiv(t.vx + mvx, 2), cdiv(t.vy + mvy, 2)
                old_cx = t.cx
                t.set_box(db)
                self.history.setdefault(t.id, []).append((self.frame, t.cx, t.cy, db[2] - db[0], db[3] - db[1]))
                t.hits = min(t.hits + 1, 255)
                t.missed = 0
                if p["static_frames"]:
                    if abs(t.cx - t.ax) > p["static_px"] or abs(t.cy - t.ay) > p["static_px"]:
                        t.ax, t.ay, t.still, t.is_static = t.cx, t.cy, 0, False
                    else:
                        t.still = min(t.still + 1, 255)
                        t.is_static = t.is_static or t.still >= p["static_frames"]
                s = self.side_of(t.cx)
                if s != 0:
                    if t.side == 0:
                        t.side = s
                    elif s != t.side and t.hits >= p["min_hits"]:
                        self.events.append(dict(frame=self.frame, id=t.id, to=s, counted=not t.is_static,
                                                from_cx=old_cx, cx=t.cx, w=db[2] - db[0], h=db[3] - db[1],
                                                steps=steps, hits=t.hits))
                        if not t.is_static:
                            if s > 0:
                                cin += 1
                            else:
                                cout += 1
                        t.side = s
        for ti, t in enumerate(self.tracks):
            if t is None or trk_used[ti]:
                continue
            t.missed += 1
            if t.missed > (p["static_frames"] if t.is_static else p["max_missed"]):
                self.tracks[ti] = None
        for d, db in enumerate(dets):
            if det_used[d]:
                continue
            for ti in range(MAX_TRACKS):
                if self.tracks[ti] is None:
                    t = Track(id=self.next_id, box=db)
                    self.next_id = self.next_id + 1 or 1
                    t.set_box(db)
                    self.history.setdefault(t.id, []).append((self.frame, t.cx, t.cy, db[2] - db[0], db[3] - db[1]))
                    t.ax, t.ay = t.cx, t.cy
                    t.side = self.side_of(t.cx)
                    self.tracks[ti] = t
                    break
        self.count_in += cin
        self.count_out += cout
        self.frame += 1
        return cin, cout

    def visible(self):
        return sum(1 for t in self.tracks if t is not None and t.missed == 0 and not t.is_static
                   and t.hits >= self.p["min_hits"])


def load(session: Path):
    phases, end = [], None
    for ln in (session / "phases.jsonl").read_text().splitlines():
        e = json.loads(ln)
        if e["event"] == "phase":
            phases.append(e)
        elif e["event"] in ("test_end", "test_aborted"):
            end = e["t"]
    for i, ph in enumerate(phases):
        ph["t_end"] = phases[i + 1]["t"] if i + 1 < len(phases) else (end or ph["t"] + ph["seconds"])
    frames = [json.loads(ln) for ln in (session / "dets.jsonl").read_text().splitlines()]
    return phases, frames


def board_crossings(frames):
    """Per-frame (in, out) increments from the board's cumulative counters.

    A counter change is accepted only when the next frame confirms it, so a
    single corrupted line cannot fake a crossing; a drop means a reboot.
    """
    inc = [(0, 0)] * len(frames)
    prev = None
    for i, f in enumerate(frames):
        cur = (f["in"], f["out"])
        nxt = (frames[i + 1]["in"], frames[i + 1]["out"]) if i + 1 < len(frames) else cur
        if prev is None:
            prev = cur
            continue
        if cur != prev and cur == nxt:
            if cur[0] >= prev[0] and cur[1] >= prev[1]:
                inc[i] = (cur[0] - prev[0], cur[1] - prev[1])
            prev = cur
    return inc


def contained(a, b, pct):
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return smaller > 0 and (ix1 - ix0) * (iy1 - iy0) * 100 > pct * smaller


def replay(frames, p, tracker=None):
    """Re-run filtering + tracking on the logged boxes (already score-sorted by
    the board). 'contain' re-applies the containment test to the logged boxes,
    which can only remove more boxes than the board did."""
    tr = tracker or Tracker(p)
    out = []
    for f in frames:
        dets = []
        for b in f["boxes"]:
            box = (b["x0"], b["y0"], b["x1"], b["y1"])
            if b["score"] < p["score"] or b["y1"] - b["y0"] < p["min_h"]:
                continue
            if p["max_w"] and b["x1"] - b["x0"] > p["max_w"]:
                continue
            if p["contain"] and any(contained(box, d, p["contain"]) for d in dets):
                continue
            dets.append(box)
        out.append((tr.step(dets), len(dets), tr.visible()))
    return out


def parse_spec(spec, base):
    p = dict(base)
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("=")
        if k not in p:
            sys.exit(f"unknown key {k}; use one of {', '.join(p)}")
        p[k] = int(v)
    return p


def report(phases, frames, inc, ndets, vis, title):
    print(f"\n== {title}")
    print(f"{'#':>2} {'phase':<34}{'frames':>7}{'w/ det':>8}{'boxes':>7}{'w/ vis':>8}   "
          f"{'in':>3} {'out':>3}   expected  ok")
    tot_in = tot_out = 0
    ok_all = True
    for i, ph in enumerate(phases):
        idx = [k for k, f in enumerate(frames) if ph["t"] <= f["t"] < ph["t_end"]]
        n = len(idx)
        wdet = sum(1 for k in idx if ndets[k] > 0)
        boxes = sum(ndets[k] for k in idx)
        wvis = sum(1 for k in idx if vis[k] > 0)
        cin = sum(inc[k][0] for k in idx)
        cout = sum(inc[k][1] for k in idx)
        tot_in += cin
        tot_out += cout
        exp = ph.get("expected")
        ok = "" if exp is None else ("yes" if (cin, cout) == tuple(exp) else "NO")
        if ok == "NO":
            ok_all = False
        if ph["kind"] == "empty" and (boxes or wvis):
            ok = (ok + f" ({boxes} false boxes, {wvis} frames with a phantom visible person)").strip()
        name = ph["prompt"][:33]
        e = "-" if exp is None else f"{exp[0]}/{exp[1]}"
        print(f"{i:>2} {name:<34}{n:>7}{wdet:>8}{boxes:>7}{wvis:>8}   {cin:>3} {cout:>3}   {e:>8}  {ok}")
    exp_in = sum(ph["expected"][0] for ph in phases if ph.get("expected"))
    exp_out = sum(ph["expected"][1] for ph in phases if ph.get("expected"))
    print(f"   total in {tot_in} / out {tot_out}  (expected {exp_in} / {exp_out}; "
          f"all scored phases {'correct' if ok_all else 'NOT correct'})")
    return tot_in, tot_out


def print_events(frames, phases, p, label):
    """Every side change of a confirmed track: when, which phase, which track and how it moved."""
    tr = Tracker(p)
    replay(frames, p, tr)
    t0 = phases[0]["t"] if phases else frames[0]["t"]

    def phase_at(t):
        for i, ph in enumerate(phases):
            if ph["t"] <= t < ph["t_end"]:
                return f"{i}:{ph['kind']}"
        return "after test" if phases and t >= phases[-1]["t_end"] else "before test"

    print(f"\n== CROSSING EVENTS ({label})  t = seconds from phase 0")
    print(f"{'t':>7} {'phase':<12}{'trk':>5} {'dir':<4}{'counted':<9}{'cx from->to':<13}{'box w x h':<11}"
          f"{'gap':>4}  track life (frame:cx/w ...)")
    for e in tr.events:
        f = frames[e["frame"]]
        hist = tr.history[e["id"]]
        life = " ".join(f"{fr - e['frame']:+d}:{cx}/{w}" for fr, cx, _, w, _ in hist
                        if e["frame"] - 6 <= fr <= e["frame"] + 2)
        print(f"{f['t'] - t0:7.1f} {phase_at(f['t']):<12}{e['id']:>5} {'in' if e['to'] > 0 else 'out':<4}"
              f"{'yes' if e['counted'] else 'static':<9}{e['from_cx']:>4} ->{e['cx']:>4}   "
              f"{e['w']:>3} x {e['h']:<4}{e['steps'] - 1:>4}  {life}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--replay", action="append", default=[],
                    help="k=v,... settings to replay, changed from --board (keys: " + ", ".join(BOARD) + "); repeatable")
    ap.add_argument("--events", action="store_true", help="list every crossing with its track")
    ap.add_argument("--board", default="", help="k=v,... settings the session was recorded with, "
                    "changed from the current firmware (default: current app_config.h)")
    args = ap.parse_args()
    board = parse_spec(args.board, BOARD)

    phases, frames = load(args.session)
    frames.sort(key=lambda f: f["t"])
    incomplete = sum(1 for f in frames if not f.get("complete", True))
    print(f"{args.session}: {len(frames)} board frames in the log, {incomplete} with a lost box line")

    b_in, b_out = report(phases, frames, board_crossings(frames), [f["dets"] for f in frames],
                         [f["visible"] for f in frames], "BOARD (as printed by the firmware)")

    # Whole log (test phases and before/after), board counters vs replay.
    binc = board_crossings(frames)
    b_in, b_out = sum(c[0] for c in binc), sum(c[1] for c in binc)
    r = replay(frames, board)
    rin, rout = sum(c[0][0] for c in r), sum(c[0][1] for c in r)
    vis_agree = sum(1 for f, c in zip(frames, r) if f["visible"] == c[2]) / max(len(frames), 1)
    print(f"\nReplay check with board settings over the whole log: in {rin} / out {rout} vs board "
          f"in {b_in} / out {b_out} -> {'matches' if (rin, rout) == (b_in, b_out) else 'DIFFERS'}; "
          f"'visible' agrees on {vis_agree:.1%} of frames")

    if args.events:
        print_events(frames, phases, board, "board settings")
    for spec in args.replay:
        if args.events:
            print_events(frames, phases, parse_spec(spec, board), spec)
        r = replay(frames, parse_spec(spec, board))
        report(phases, frames, [c[0] for c in r], [c[1] for c in r], [c[2] for c in r], f"REPLAY {spec}")


if __name__ == "__main__":
    main()
