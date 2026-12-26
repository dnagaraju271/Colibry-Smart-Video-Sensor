#!/usr/bin/env python3
"""Read-only check of dataset/board_cam labels (never writes to dataset/).

    python3 tools/check_labels.py            # prints a markdown report
    python3 tools/check_labels.py --out report.md

Reports: labelled / unlabelled / excluded, boxes per frame, manual vs board
boxes, sanity checks (outside the 160x120 frame, < 4x4 px, width > 1.5 x
height, two boxes with IoU > 0.7), the edge frames (those with a "note"), and
the class balance the export (tools/export_board_cam.py) will produce.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "board_cam"
W, H = 160, 120


def iou(a, b):
    ix = max(0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
    iy = max(0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    inter = ix * iy
    union = ((a["x1"] - a["x0"]) * (a["y1"] - a["y0"]) + (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]) - inter)
    return inter / union if union > 0 else 0.0


def box_str(b):
    return f"{b['x0']},{b['y0']}–{b['x1']},{b['y1']}" + (" (manual)" if b.get("manual") else " (board)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="also write the report here")
    args = ap.parse_args()

    L = []
    person = sorted((DATASET / "person").glob("*.json"))
    rows, bad = [], []
    for js in person:
        try:
            m = json.loads(js.read_text())
        except ValueError as e:
            bad.append(f"{js.name}: {e}")
            continue
        if not js.with_suffix(".png").exists():
            bad.append(f"{js.name}: no .png")
        rows.append((js.stem, m))

    unlab = [n for n, m in rows if not m.get("labelled")]
    excl = [n for n, m in rows if m.get("exclude")]
    used = [(n, m) for n, m in rows if m.get("labelled") and not m.get("exclude")]
    L += ["## 1. Labelled", f"- person/: {len(rows)} frames, **{len(rows) - len(unlab)} labelled**, "
          f"**{len(unlab)} not labelled**, **{len(excl)} excluded** (X)."]
    if unlab:
        L.append("- Not labelled: " + ", ".join(f"`{n}`" for n in unlab))
    if excl:
        L.append("- Excluded: " + ", ".join(f"`{n}`" for n in excl))
    if bad:
        L.append("- **Unreadable / missing image:** " + "; ".join(bad))

    nb = {0: [], 1: [], 2: []}
    man = kept = 0
    for n, m in used:
        bx = m.get("boxes", [])
        nb[min(len(bx), 2)].append(n)
        man += sum(bool(b.get("manual")) for b in bx)
        kept += sum(not b.get("manual") for b in bx)
    L += ["", "## 2. Boxes (labelled, not excluded frames)",
          "| Boxes | Frames |", "|---|---|",
          f"| 0 (saved empty) | {len(nb[0])} |", f"| 1 | {len(nb[1])} |", f"| 2+ | {len(nb[2])} |",
          f"- {man + kept} boxes: **{man} manual**, **{kept} kept from the board**."]
    if nb[2]:
        L.append("- 2+ boxes: " + ", ".join(f"`{n}`" for n in nb[2]))
    if nb[0]:
        L.append("- Saved empty: " + ", ".join(f"`{n}`" for n in nb[0]))

    chk = {"outside": [], "small": [], "wide": [], "overlap": []}
    for n, m in rows:
        bx = m.get("boxes", [])
        for b in bx:
            w, h = b["x1"] - b["x0"], b["y1"] - b["y0"]
            if b["x0"] < 0 or b["y0"] < 0 or b["x1"] > W - 1 or b["y1"] > H - 1:
                chk["outside"].append(f"`{n}` {box_str(b)}")
            if w < 4 or h < 4:
                chk["small"].append(f"`{n}` {w}x{h}")
            if w > 1.5 * h:
                chk["wide"].append(f"`{n}` {w}x{h}")
        for i in range(len(bx)):
            for j in range(i + 1, len(bx)):
                v = iou(bx[i], bx[j])
                if v > 0.7:
                    chk["overlap"].append(f"`{n}` boxes {i},{j} IoU {v:.2f}")
    L += ["", "## 3. Sanity checks", "| Check | Result |", "|---|---|"]
    for k, title in (("outside", "Outside 160x120"), ("small", "Smaller than 4x4 px"),
                     ("wide", "Width > 1.5 x height"), ("overlap", "Two boxes IoU > 0.7")):
        L.append(f"| {title} | {'none' if not chk[k] else '; '.join(chk[k])} |")

    L += ["", "## 4. Edge frames (frames with a note)",
          "| Frame | Board boxes | Now | Labelled | Excluded |", "|---|---|---|---|---|"]
    for n, m in rows:
        if "note" not in m:
            continue
        bb = m.get("board_boxes", m.get("boxes", []) if not m.get("labelled") else [])
        now = "; ".join(box_str(b) for b in m.get("boxes", [])) or "empty"
        L.append(f"| `{n}` | {len(bb)} | {now} | {'yes' if m.get('labelled') else 'NO'} | "
                 f"{'**yes**' if m.get('exclude') else ''} |")

    neg = sorted((DATASET / "negative").glob("*.json"))
    neg_ex = sum(bool(json.loads(j.read_text()).get("exclude")) for j in neg)
    p_frames = len(nb[1]) + len(nb[2])
    empty = len(nb[0]) + len(neg) - neg_ex
    tot = p_frames + empty
    L += ["", "## 5. Class balance the export will use",
          "| | Frames | Share |", "|---|---|---|",
          f"| With a person | {p_frames} | {100 * p_frames / max(tot, 1):.1f} % |",
          f"| Empty | {empty} = {len(nb[0])} empty in person/ + {len(neg) - neg_ex} negative/ "
          f"(board boxes ignored) | {100 * empty / max(tot, 1):.1f} % |",
          f"| Left out | {len(excl)} excluded + {len(unlab)} unlabelled (person/), {neg_ex} excluded (negative/) | |",
          f"- Ready for export: **{'yes' if not unlab and not bad and not any(chk.values()) else 'no'}** "
          "(all person frames labelled or excluded, no unreadable file, no sanity hit)."]
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
