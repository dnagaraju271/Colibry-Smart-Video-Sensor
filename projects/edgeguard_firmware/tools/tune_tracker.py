#!/usr/bin/env python3
"""Tune the tracker/counter on recorded walk sessions with the firmware's own C
tracker (test/replay_tracker.c links edgeguard_postproc.c unchanged).

    make test/replay_tracker      # or: cc -O2 -I. edgeguard_postproc.c test/replay_tracker.c -lm -o test/replay_tracker
    python3 tools/tune_tracker.py                 # baseline + grid search over walk_sessions/*
    python3 tools/tune_tracker.py --only-baseline

Input per session: dets.jsonl (the board's 'F' boxes: after the score threshold,
NMS and the background gate, i.e. exactly what eg_track received), phases.jsonl
(prompts with expected in/out), uart.jsonl (fps; 'EG_BG <f> st=hold' frames get
no new tracks, as eg_bg_frame does on the board). Frame gaps (EG_SKIP) are fed
as empty frames; a frame number that drops (reboot) starts a fresh tracker.
Durations are turned into frames at each session's fps like main.c apply_fps().

Score: a phase with an expected count is correct when the replayed in/out equal
it (same time windows as tools/walk_report.py). "False counts" = counts in
phases expected 0/0 (empty room, waiting out of view, sitting). Grid search:
keep configurations with zero false counts, then the most correct phases, then
the smallest total count error; ties go to the values closest to the current
ones.

Limits: the boxes come from the detector of the day (mostly edgeguard_v2) and
after the board's score threshold (0.50), so the score can only be raised; few
sessions and walks, so the best grid point is likely overfitted: the report
also lists how many configurations reach the same score.
"""
import argparse
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FW = HERE.parent
sys.path.insert(0, str(HERE))
from walk_report import load, session_fps, frames_for_ms, board_crossings  # noqa: E402

BIN = FW / "test" / "replay_tracker"
# Current app_config.h values (EG_SCORE_THRESHOLD 0.50, EG_LINE_HYSTERESIS_PX 8, ...)
BASE = dict(score=50, hyst=8, side_ms=500, min_travel=30, match_dist=30, missed_ms=1500,
            static_ms=5000, min_hits=2, size_gate=20, match_iou=20)
GRID = dict(score=[50, 55, 60], hyst=[4, 8, 12], side_ms=[0, 250, 500, 750],
            min_travel=[10, 20, 30, 40], match_dist=[30, 40, 50, 60])


def session_input(s: Path):
    phases, frames = load(s)
    fps = session_fps(s)
    hold = set()
    u = s / "uart.jsonl"
    if u.exists():
        for ln in u.read_text().splitlines():
            m = re.match(r"EG_BG (\d+) st=hold", json.loads(ln).get("line", ""))
            if m:
                hold.add(int(m.group(1)))
    segs, cur, last = [], [], None
    for f in frames:
        if last is not None and f["frame"] <= last:
            segs.append(cur)
            cur = []
        cur.append(f)
        last = f["frame"]
    if cur:
        segs.append(cur)
    texts = []
    for seg in segs:
        lines, byframe = [], {}
        prev = None
        for f in seg:
            if prev is not None:
                for g in range(prev + 1, f["frame"]):          # skipped frames: empty
                    lines.append(f"{g} 0 0")
            bx = " ".join(f"{b['x0']} {b['y0']} {b['x1']} {b['y1']} {b['score']}" for b in f["boxes"])
            lines.append(f"{f['frame']} {int(f['frame'] in hold)} {len(f['boxes'])} {bx}".rstrip())
            byframe[f["frame"]] = f["t"]
            prev = f["frame"]
        texts.append(("\n".join(lines) + "\n", byframe))
    # Only phases the log covers are scored: frames for at least half the phase
    # (the logger lost whole stretches of some sessions).
    for ph in phases:
        n = sum(1 for f in frames if ph["t"] <= f["t"] < ph["t_end"])
        ph["covered"] = n >= 0.5 * fps * (ph["t_end"] - ph["t"])
    inc = board_crossings(frames)
    board = (sum(i[0] for i in inc), sum(i[1] for i in inc))
    return dict(name=s.name, phases=phases, frames=frames, fps=fps, segs=texts, board=board)


def args_for(p, fps):
    return [f"score={p['score']}", f"hyst={p['hyst']}", f"min_travel={p['min_travel']}",
            f"match_dist={p['match_dist']}", f"min_hits={p['min_hits']}", f"size_gate={p['size_gate']}",
            f"match_iou={p['match_iou']}",
            f"side_confirm={frames_for_ms(p['side_ms'], fps) if p['side_ms'] else 1}",
            f"max_missed={frames_for_ms(p['missed_ms'], fps)}",
            f"static_frames={frames_for_ms(p['static_ms'], fps) if p['static_ms'] else 0}"]


def replay(sess, p):
    events = []                                    # (t, d_in, d_out)
    for text, byframe in sess["segs"]:
        out = subprocess.run([str(BIN)] + args_for(p, sess["fps"]), input=text, capture_output=True,
                             text=True, check=True).stdout
        pin = pout = 0
        for ln in out.splitlines():
            fr, ci, co = map(int, ln.split())
            t = byframe.get(fr)
            if t is None:                          # crossing on a filled-in (skipped) frame
                t = byframe[max(k for k in byframe if k < fr)]
            events.append((t, ci - pin, co - pout))
            pin, pout = ci, co
    return events


GRACE_S = 3.0   # a count this soon after a phase starts belongs to the previous phase


def score(sess, events):
    """Counts per phase; a count in the first GRACE_S after a walk phase ends is
    credited to that walk (a crossing is confirmed up to ~2 s after the line at
    2 fps, often after the prompt has moved on). The first phase of a
    session (tester walking out of view to start) is not scored."""
    res = dict(scored=0, correct=0, err=0, false=0, walks_ok=0, walks=0)
    phs = sess["phases"]
    for i, ph in enumerate(phs):
        exp = ph.get("expected")
        if exp is None or not ph["covered"] or i == 0:
            continue
        walk = lambda q: q["kind"].startswith("walk")  # noqa: E731
        t0 = ph["t"] + (GRACE_S if i > 0 and walk(phs[i - 1]) and not walk(ph) else 0.0)
        t1 = ph["t_end"]
        if walk(ph) and i + 1 < len(phs) and not walk(phs[i + 1]):
            t1 = phs[i + 1]["t"] + GRACE_S
        ci = sum(e[1] for e in events if t0 <= e[0] < t1)
        co = sum(e[2] for e in events if t0 <= e[0] < t1)
        res["scored"] += 1
        res["correct"] += (ci, co) == tuple(exp)
        res["err"] += abs(ci - exp[0]) + abs(co - exp[1])
        if tuple(exp) == (0, 0):
            res["false"] += ci + co
        else:
            res["walks"] += 1
            res["walks_ok"] += (ci, co) == tuple(exp)
    return res


def total(sessions, p):
    tot = dict(scored=0, correct=0, err=0, false=0, walks_ok=0, walks=0)
    per = {}
    for s in sessions:
        r = score(s, replay(s, p))
        per[s["name"]] = r
        for k in tot:
            tot[k] += r[k]
    return tot, per


def fmt(t):
    return (f"phases correct {t['correct']}/{t['scored']}, walks correct {t['walks_ok']}/{t['walks']}, "
            f"count error {t['err']}, false counts in empty/wait/sit phases {t['false']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="*", default=None)
    ap.add_argument("--only-baseline", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="JSON report")
    a = ap.parse_args()
    if not BIN.exists():
        sys.exit(f"build {BIN} first: cc -O2 -I. edgeguard_postproc.c test/replay_tracker.c -lm -o test/replay_tracker")
    dirs = [Path(x) for x in a.sessions] if a.sessions else sorted(p for p in (FW / "walk_sessions").iterdir()
                                                                     if (p / "dets.jsonl").exists())
    sessions = [session_input(d) for d in dirs]
    for s in sessions:
        print(f"{s['name']}: {s['fps']} fps, {sum(ph['covered'] and ph.get('expected') is not None for ph in s['phases'])} covered scored phases, {len(s['frames'])} frames, {len(s['segs'])} boot segment(s), "
              f"{sum(1 for ph in s['phases'] if ph.get('expected'))} scored phases")
    base_t, base_per = total(sessions, BASE)
    print("\nBASELINE (current app_config.h):", fmt(base_t))
    for s in sessions:
        r = base_per[s["name"]]
        ev = replay(s, BASE)
        rin, rout = sum(e[1] for e in ev), sum(e[2] for e in ev)
        print(f"  {s['name']}: {r['correct']}/{r['scored']} phases, walks {r['walks_ok']}/{r['walks']}, "
              f"false {r['false']} | whole log: replay in/out {rin}/{rout}, board {s['board'][0]}/{s['board'][1]}")
    report = dict(baseline=dict(params=BASE, total=base_t, per_session=base_per))
    if not a.only_baseline:
        keys = list(GRID)
        results = []
        for vals in itertools.product(*GRID.values()):
            p = dict(BASE, **dict(zip(keys, vals)))
            t, per = total(sessions, p)
            dist = sum(abs(GRID[k].index(p[k]) - GRID[k].index(BASE[k])) for k in keys)
            results.append((t, per, p, dist))
        zero = [r for r in results if r[0]["false"] == 0]
        ok = zero or sorted(results, key=lambda r: r[0]["false"])[:max(1, len(results) // 10)]
        ok.sort(key=lambda r: (r[0]["false"], -r[0]["correct"], r[0]["err"], r[3]))
        best_t, best_per, best_p, _ = ok[0]
        same = sum(1 for r in ok if (r[0]["false"], r[0]["correct"], r[0]["err"]) ==
                   (best_t["false"], best_t["correct"], best_t["err"]))
        print(f"\nBEST of {len(results)} ({len(zero)} with zero false counts"
              f"{'' if zero else ': none, so fewest false counts first'}; {same} reach the same score):")
        print("  ", {k: best_p[k] for k in keys}, "\n  ", fmt(best_t))
        for n, r in best_per.items():
            print(f"  {n}: {r['correct']}/{r['scored']} phases, walks {r['walks_ok']}/{r['walks']}, false {r['false']}")
        print("\nTop 8:")
        for t, _, p, d in ok[:8]:
            print("  ", {k: p[k] for k in keys}, f"correct {t['correct']} err {t['err']} false {t['false']}")
        report["best"] = dict(params=best_p, total=best_t, per_session=best_per, same_score=same,
                              grid=GRID, n_configs=len(results), n_zero_false=len(ok))
    if a.out:
        a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
