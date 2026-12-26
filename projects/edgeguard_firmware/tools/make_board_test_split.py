#!/usr/bin/env python3
"""Split the 160 board validation frames of board_cam_v1 into a tuning set and a
held-out TEST set (2026-12-20), by time chunk, before any result is looked at.

Every other labelled board frame is in the training split of edgeguard_aidge_v2,
so the test set can only come from the old validation frames. Those were never
trained on (aidge_v2 used them only to pick its best epoch, which, if anything,
favours aidge_v2 on them).

Rule (fixed in advance, no tuning): the 10 validation chunks of manifest.json
(30 s time chunks, see tools/export_board_cam.py) are taken in time order,
person chunks (any person frame) and empty chunks separately, and alternate
val, test, val, test, ... Whole chunks only: neighbouring frames are
near-duplicates and must not end up on both sides.

    python3 tools/make_board_test_split.py ~/edgeguard_data/board_cam_v1 models/board_test_split.json
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ds, out = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads((ds / "manifest.json").read_text())
chunks = [c for c in man["chunks"] if c["split"] == "val"]
fmt = "%Y-%m-%d %H:%M:%S"
names = sorted(p.stem for p in (ds / "images" / "val").glob("bc_*.png"))


def t(name):                       # bc_board_20261207_170452_123_012345
    _, _, d, hms, ms, _ = name.split("_")
    return datetime.strptime(d + hms, "%Y%m%d%H%M%S").timestamp() + int(ms) / 1000


def members(c):
    a = datetime.strptime(c["start"], fmt).timestamp()
    b = datetime.strptime(c["end"], fmt).timestamp() + 1
    return [n for n in names if a <= t(n) < b]


person = [c for c in chunks if c["person"] > 0]
empty = [c for c in chunks if c["person"] == 0]
split = {"val": [], "test": []}
for group in (person, empty):
    for k, c in enumerate(sorted(group, key=lambda c: c["start"])):
        split["val" if k % 2 == 0 else "test"] += members(c)
assigned = split["val"] + split["test"]
assert sorted(assigned) == names, (len(assigned), len(names))


def count(lst):
    lab = ds / "labels" / "val"
    p = sum(bool((lab / f"{n}.txt").read_text().strip()) for n in lst)
    return {"frames": len(lst), "person": p, "empty": len(lst) - p}


info = {"created": "2026-12-20", "dataset": str(ds.name), "rule": __doc__.split("Rule")[1].strip(),
        "counts": {k: count(v) for k, v in split.items()}, "val": sorted(split["val"]), "test": sorted(split["test"])}
out.write_text(json.dumps(info, indent=1))
print(json.dumps(info["counts"]))
