#!/usr/bin/env python3
"""Parse EdgeGuard run-mode UART lines despite the link's single-bit flips.

The board's UART flips single high bits in ~5% of characters (measured on the
calibration dumps): bit 7 on letters ('f' -> 0xE6), bit 6 on digits ('2' -> 'r'),
and bit 6 on punctuation (' ' -> '`', '=' -> '}', '.' -> 'n', ':' -> 'z').
Lines are decoded as latin-1 (one char per byte), bit 7 is cleared (the
firmware prints only ASCII), and the regexes below accept both the clean and the
flipped form of every structural character. Numbers are repaired digit by digit.

Lines understood (see main.c postprocess_and_report):
    F <frame> dets=<n> visible=<n> in=<n> out=<n> total=<n>
      box <i>: x=<x0>..<x1> y=<y0>..<y1> score=<pct>%
    CROSSING +<n> -> in=<n> out=<n>
    EG_FRAME <n> received (camif img_count=<n>) fps=<n> cam_missed=<n> skipped=<n>
      ovf=<n> sizeerr=<n> late=<n> mean=<n> top=<n> mid=<n> bot=<n>   (parse_stats)
"""
import re

_NUM = r"([-m]?[0-9p-y]+)"           # digit, or digit with bit 6 set; '-' or 'm'
_EQ = r"[=}]"
_DOT2 = r"[.n][.n]"
_SP = r"[ `]"

F_RE = re.compile(r"^[F\x06]" + _SP + _NUM + (_SP + r"\S*?" + _EQ + _NUM) * 5)
BOX_RE = re.compile(r"ox" + _SP + _NUM + r"[:z]" + _SP + r"[x8]" + _EQ + _NUM + _DOT2 + _NUM +
                    _SP + r"[y9]" + _EQ + _NUM + _DOT2 + _NUM + _SP + r"\S*?" + _EQ + _NUM)


STATS_KEYS = ("frame", "fps", "cam_missed", "skipped", "ovf", "sizeerr", "late", "mean", "top", "mid", "bot")
STATS_RE = re.compile(r"EG_FRAME" + _SP + _NUM + r".*?fps" + _EQ + _NUM + "".join(
    _SP + k + _EQ + _NUM for k in ("cam_missed", "skipped", "ovf", "sizeerr", "late", "mean", "top", "mid", "bot")))


def parse_stats(line: str):
    """EG_FRAME health line (every 10 frames, cumulative counters) -> dict or None."""
    m = STATS_RE.search(line)
    if not m:
        return None
    v = [fix_num(g) for g in m.groups()]
    return None if None in v else dict(zip(STATS_KEYS, v))


def clean_line(raw: bytes) -> str:
    """Bytes of one UART line -> str with bit 7 cleared, '\\r' stripped."""
    return bytes(b & 0x7F for b in raw).decode("latin-1").rstrip("\r\n")


def fix_num(tok: str):
    """'1r' -> 12, 'm5' -> -5. Returns None if a char is not a (flipped) digit."""
    neg = tok[:1] in "-m"
    tok = tok[1:] if neg else tok
    val = 0
    for c in tok:
        o = ord(c)
        if 0x30 <= o <= 0x39:
            d = o - 0x30
        elif 0x70 <= o <= 0x79:
            d = o - 0x70
        else:
            return None
        val = val * 10 + d
    return -val if neg else val


def parse_line(line: str):
    """Return ('F', dict) | ('box', dict) | None for one cleaned UART line."""
    m = F_RE.match(line)
    if m:
        v = [fix_num(g) for g in m.groups()]
        if None in v:
            return None
        f, dets, vis, cin, cout, tot = v
        if cin + cout != tot or dets > 16 or vis > 16:   # self-check against 2-bit errors
            return None
        return "F", {"frame": f, "dets": dets, "visible": vis, "in": cin, "out": cout}
    m = BOX_RE.search(line)
    if m:
        v = [fix_num(g) for g in m.groups()]
        if None in v:
            return None
        i, x0, x1, y0, y1, score = v
        if not (-8 <= x0 <= x1 <= 168 and -8 <= y0 <= y1 <= 128 and 0 <= score <= 100):
            return None
        return "box", {"i": i, "x0": x0, "x1": x1, "y0": y0, "y1": y1, "score": score}
    return None


class FrameAssembler:
    """Groups 'F' lines with the 'box' lines that follow them.

    feed() returns a completed frame dict (with its boxes) when the next 'F'
    line arrives, else None. A frame whose box count does not match 'dets'
    lost a line to corruption and is flagged with 'complete': False.
    """

    def __init__(self):
        self.cur = None

    def feed(self, kind, data, t):
        done = None
        if kind == "F":
            done = self.flush()
            self.cur = dict(data, t=t, boxes=[])
        elif kind == "box" and self.cur is not None:
            self.cur["boxes"].append(data)
        return done

    def flush(self):
        done, self.cur = self.cur, None
        if done is not None:
            done["complete"] = len(done["boxes"]) == done["dets"]
        return done
