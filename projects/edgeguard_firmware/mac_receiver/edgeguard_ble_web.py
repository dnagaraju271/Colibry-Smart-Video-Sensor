#!/usr/bin/env python3
"""EdgeGuard BLE receiver for the Mac: people in/out on a local web page.

The nRF52832 on the Colibry Tiny Evalboard advertises as "ColibryNPU" with
manufacturer data (company 0xABAA) carrying the 8 bytes the firmware sends:

    id(2) = 0x54AC little-endian | seq(1) | in(2) | out(2) | visible(1)

The board sends on boot (B), on every counted crossing (C), on a count reset
(R) and as a heartbeat every EG_BLE_HEARTBEAT_MS (H, 10 s; 30 s in the
low-power build lp=5: use --heartbeat 30). The UART shows
the same message as "EG_BLE <why> seq=.. in=.. out=.. visible=..".
Every message has a new seq, so this script counts a message once even though
the nRF repeats the same advertisement every advertising interval.

Battery voltage (firmware with EG_BLE_VBAT): about 1 s after each heartbeat
and the boot message the board sends a second message, same company ID:

    id(2) = 0x54AD | seq(1) | vbat_mv(2) | adc(2, signed) | why(1, 'H'/'B')

seq is the seq of the counts message it belongs to. Each new reading goes to
a separate CSV (--vbat-log) and onto the voltage plot on the page. The plot
and the battery-life estimate reload that CSV on start, so the receiver can
be restarted during a long test: use a new --vbat-log file for each battery.

    python3 edgeguard_ble_web.py            # scan + page at http://127.0.0.1:8080
    python3 edgeguard_ble_web.py --demo     # no Bluetooth: fake counts (page test)
    python3 edgeguard_ble_web.py --raw      # also print every advertisement seen
    python3 edgeguard_ble_web.py --heartbeat 30 --vbat-log lipo_test1.csv

Needs only python3 + bleak. First run: macOS asks to allow Bluetooth for the
terminal app (System Settings > Privacy & Security > Bluetooth).
"""
import argparse
import asyncio
import csv
import json
import math
import os
import random
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

COMPANY_ID = 0xABAA
DEMO_ID = 0x54AC
VBAT_ID = 0x54AD
MAX_PLOT_POINTS = 1500
RESTART_MERGE_S = 5
VBAT_MIN_VALID_MV = 1000
HEARTBEAT_S = 10.0          # must match EG_BLE_HEARTBEAT_MS in app_config.h
HERE = os.path.dirname(os.path.abspath(__file__))


def decode(manufacturer_data):
    """bleak manufacturer_data {company: bytes} ->
    ("counts", (seq, in, out, visible)) or ("vbat", (seq, vbat_mv, adc, why)) or None.
    bleak strips the 2 company-ID bytes, so the payload starts with the id."""
    data = manufacturer_data.get(COMPANY_ID)
    if data is None or len(data) < 8:
        return None
    data = bytes(data)
    msg_id = struct.unpack_from("<H", data, 0)[0]
    if msg_id == DEMO_ID:
        return "counts", struct.unpack_from("<BHHB", data, 2)
    if msg_id == VBAT_ID:
        seq, mv, adc, why = struct.unpack_from("<BHhB", data, 2)
        return "vbat", (seq, mv, adc, chr(why) if 32 <= why < 127 else "?")
    return None


def linear_fit(points):
    """Least squares y = a + b*x over [(x, y)] -> (a, b) or None."""
    n = len(points)
    if n < 2:
        return None
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    if sxx <= 0:
        return None
    b = sum((p[0] - mx) * (p[1] - my) for p in points) / sxx
    return my - b * mx, b


def downsample(hist, n_max):
    """[(t, mv)] -> at most n_max points: mean of each time-ordered bucket."""
    if len(hist) <= n_max:
        return [[round(t, 1), mv] for t, mv in hist]
    out, step = [], len(hist) / n_max
    for i in range(n_max):
        chunk = hist[int(i * step):int((i + 1) * step)] or [hist[-1]]
        out.append([round(sum(c[0] for c in chunk) / len(chunk), 1),
                    round(sum(c[1] for c in chunk) / len(chunk), 1)])
    return out


class State:
    def __init__(self, heartbeat_s, log_path, vbat_log_path=None, cutoff_mv=3300,
                 fit_hours=6.0, vbat_scale=1.0):
        self.lock = threading.Lock()
        self.heartbeat_s = heartbeat_s
        self.started = time.time()
        self.seq = None
        self.cin = self.cout = self.visible = 0
        self.rssi = None
        self.address = ""
        self.last_msg = None          # time of the last new seq
        self.msgs = 0                 # new messages (distinct seq)
        self.adv_seen = 0             # advertisements seen (with repeats)
        self.seq_gaps = 0             # messages missed between two received ones
        self.gaps = []                # recent gaps between messages, s
        self.events = []              # newest first
        self.log_path = log_path
        if log_path:
            new = not os.path.exists(log_path)
            self.log_f = open(log_path, "a", newline="")
            self.log = csv.writer(self.log_f)
            if new:
                self.log.writerow(["time", "seq", "in", "out", "visible", "rssi", "kind"])
        else:
            self.log = None
        # Battery voltage
        self.cutoff_mv, self.fit_hours, self.vbat_scale = cutoff_mv, fit_hours, vbat_scale
        self.vbat = None              # last reading: dict
        self.vbat_key = None          # (seq, adc) of the last reading, to drop repeats
        self.vbat_hist = []           # [(unix time, mV after --vbat-scale)]
        self.vbat_msgs = 0
        self.vbat_invalid = 0         # readings below VBAT_MIN_VALID_MV (not plotted)
        self.vbat_log_path = vbat_log_path
        self.vbat_log = None
        # Board restarts (brown-out on a coin cell): a 'B' VBAT reading, or the
        # counts seq jumping back to a fresh boot's 0.. A boot shows both within
        # ~2 s: detections closer than RESTART_MERGE_S are one restart.
        self.restarts = []            # [(unix time, how)]
        self.restart_log = None
        if vbat_log_path:
            rpath = os.path.splitext(vbat_log_path)[0] + "_restarts.csv"
            self._load_restarts(rpath)
            new = not os.path.exists(rpath) or os.path.getsize(rpath) == 0
            self.restart_log_f = open(rpath, "a", newline="")
            self.restart_log = csv.writer(self.restart_log_f)
            if new:
                self.restart_log.writerow(["time", "unix", "how", "seq", "last_vbat_mv"])
                self.restart_log_f.flush()
            self._load_vbat(vbat_log_path)
            new = not os.path.exists(vbat_log_path) or os.path.getsize(vbat_log_path) == 0
            self.vbat_log_f = open(vbat_log_path, "a", newline="")
            self.vbat_log = csv.writer(self.vbat_log_f)
            if new:
                self.vbat_log.writerow(["time", "unix", "seq", "vbat_mv", "adc", "why", "rssi"])
                self.vbat_log_f.flush()

    def _load_vbat(self, path):
        """Earlier readings of this test (receiver restarted): back onto the plot."""
        if not os.path.exists(path):
            return
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    t, adc = float(row["unix"]), int(row["adc"])
                    board_mv = float(row.get("vbat_mv") or 0)
                except (KeyError, TypeError, ValueError):
                    continue
                if self._mv(adc, board_mv) < VBAT_MIN_VALID_MV:
                    continue
                self.vbat_hist.append((t, self._mv(adc, board_mv)))
        self.vbat_hist.sort()
        if self.vbat_hist:
            print(f"VBAT: {len(self.vbat_hist)} earlier readings loaded from {path}", flush=True)

    def _load_restarts(self, path):
        if not os.path.exists(path):
            return
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    self.restarts.append((float(row["unix"]), row.get("how", "")))
                except (KeyError, TypeError, ValueError):
                    continue
        if self.restarts:
            print(f"Restarts: {len(self.restarts)} earlier ones loaded from {path}", flush=True)

    def _note_restart(self, now, how, seq):
        """Caller holds the lock. True if this is a new restart (not the same boot again)."""
        if self.restarts and now - self.restarts[-1][0] < RESTART_MERGE_S:
            return False
        last_mv = self.vbat_hist[-1][1] if self.vbat_hist else ""
        self.restarts.append((now, how))
        if self.restart_log:
            self.restart_log.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                                       round(now, 1), how, seq, last_mv])
            self.restart_log_f.flush()
        print(f"{time.strftime('%H:%M:%S', time.localtime(now))}  *** BOARD RESTARTED ({how}), "
              f"restart #{len(self.restarts)}, last VBAT {last_mv} mV", flush=True)
        return True

    def _mv(self, adc, board_mv):
        """mV from the raw ADC (12 bit, 3.6 V full scale, divider 3.2), times --vbat-scale."""
        mv = adc * 3600.0 * 3.2 / 4096.0 if adc > 0 else float(board_mv)
        return round(mv * self.vbat_scale, 1)

    def update_vbat(self, seq, board_mv, adc, why, rssi, address):
        now = time.time()
        with self.lock:
            self.adv_seen += 1
            self.rssi, self.address = rssi, address
            if (seq, adc) == self.vbat_key:
                return None           # repeat of the same advertisement
            self.vbat_key = (seq, adc)
            # Below VBAT_MIN_VALID_MV the board could not run (EXT_VBAT min 2.0 V): the nRF
            # sampled ~0 V (divider not settled/enabled), not the battery. Board log
            # 2026-12-10: adc -11..+2 with a fresh CR927.
            mv = self._mv(adc, board_mv)
            valid = mv >= VBAT_MIN_VALID_MV
            if not valid:
                mv = None
            # A boot reading is a restart unless it is the start of this test
            # (no earlier reading in this log).
            if why == "B" and self.vbat_hist:
                self._note_restart(now, "boot VBAT", seq)
            self.vbat = {"t": now, "seq": seq, "mv": mv, "board_mv": board_mv,
                         "adc": adc, "why": why, "rssi": rssi, "valid": valid}
            self.vbat_msgs += 1
            if valid:
                self.vbat_hist.append((now, mv))
            else:
                self.vbat_invalid += 1
            if self.vbat_log:
                self.vbat_log.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                                        round(now, 1), seq, mv if valid else "", adc, why, rssi])
                self.vbat_log_f.flush()
            return self.vbat

    def vbat_summary(self):
        """Current voltage (median of the last 10), trend and a linear life estimate."""
        h = self.vbat_hist
        if not h:
            return None
        recent = sorted(mv for _, mv in h[-10:])
        cur = recent[len(recent) // 2]
        t_end = h[-1][0]
        window = [(t, mv) for t, mv in h if t >= t_end - self.fit_hours * 3600]
        span_h = (window[-1][0] - window[0][0]) / 3600 if len(window) > 1 else 0.0
        fit = linear_fit([((t - t_end) / 3600, mv) for t, mv in window])
        slope = fit[1] if fit else None   # mV per hour
        hours_left = None
        # Only once the trend rests on enough data: >= 1 h and > 20 readings.
        if slope is not None and span_h >= 1 and len(window) > 20 and slope < 0:
            hours_left = max(0.0, (cur - self.cutoff_mv) / -slope)
        return {"mv": cur, "min": min(mv for _, mv in h), "max": max(mv for _, mv in h),
                "first_t": h[0][0], "last_t": t_end, "n": len(h),
                "run_h": (t_end - h[0][0]) / 3600, "fit_h": span_h, "fit_n": len(window),
                "slope_mv_h": slope, "hours_left": hours_left,
                "drop_mv": round(h[0][1] - cur, 1)}

    def vbat_series(self):
        with self.lock:
            return {"points": downsample(self.vbat_hist, MAX_PLOT_POINTS),
                    "cutoff_mv": self.cutoff_mv, "n": len(self.vbat_hist)}

    def update(self, seq, cin, cout, vis, rssi, address):
        now = time.time()
        with self.lock:
            self.adv_seen += 1
            self.rssi, self.address = rssi, address
            if seq == self.seq and (cin, cout) == (self.cin, self.cout):
                return None           # repeat of the same advertisement
            kind = "heartbeat"
            # seq back to a fresh boot's first values (not a 255 -> 0 wrap)
            seq_back = (self.seq is not None and ((seq - self.seq - 1) & 0xFF) >= 128
                        and seq < 16)
            if self.seq is None:
                kind = "first"
            elif seq_back:
                kind = "restart"
            elif (cin, cout) != (self.cin, self.cout):
                if cin + cout < self.cin + self.cout:
                    kind = "reset" if cin + cout == 0 else "restart"
                else:
                    kind = "change"
            if kind == "restart":
                self._note_restart(now, "seq back to %d" % seq if seq_back else "counts dropped", seq)
            if self.seq is not None:
                gap = (seq - self.seq - 1) & 0xFF
                if gap < 128 and not seq_back:
                    self.seq_gaps += gap
                if self.last_msg:
                    self.gaps = (self.gaps + [round(now - self.last_msg, 1)])[-20:]
            d_in, d_out = cin - self.cin, cout - self.cout
            self.seq, self.cin, self.cout, self.visible = seq, cin, cout, vis
            self.last_msg = now
            self.msgs += 1
            ev = {"t": now, "seq": seq, "in": cin, "out": cout, "visible": vis,
                  "rssi": rssi, "kind": kind, "d_in": d_in, "d_out": d_out}
            if kind != "heartbeat":
                self.events = ([ev] + self.events)[:50]
            if self.log:
                self.log.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                                   seq, cin, cout, vis, rssi, kind])
                self.log_f.flush()
            return ev

    def snapshot(self):
        now = time.time()
        with self.lock:
            age = None if self.last_msg is None else now - self.last_msg
            if age is None:
                link = "waiting"
            elif age <= 2.5 * self.heartbeat_s:
                link = "ok"
            else:
                link = "stale"
            return {"in": self.cin, "out": self.cout, "total": self.cin + self.cout,
                    "inside": self.cin - self.cout, "visible": self.visible,
                    "seq": self.seq, "rssi": self.rssi, "address": self.address,
                    "age": age, "link": link, "msgs": self.msgs, "adv_seen": self.adv_seen,
                    "seq_gaps": self.seq_gaps, "gaps": self.gaps, "events": self.events,
                    "heartbeat_s": self.heartbeat_s, "uptime": now - self.started,
                    "now": now, "vbat": self.vbat, "vbat_msgs": self.vbat_msgs,
                    "vbat_invalid": self.vbat_invalid,
                    "vbat_summary": self.vbat_summary(), "cutoff_mv": self.cutoff_mv,
                    "fit_hours": self.fit_hours, "vbat_scale": self.vbat_scale,
                    "vbat_log": os.path.basename(self.vbat_log_path or ""),
                    "restarts": [{"t": t, "how": h} for t, h in self.restarts[-10:]],
                    "n_restarts": len(self.restarts)}


def make_handler(state, page):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/state"):
                body = json.dumps(state.snapshot()).encode()
                ctype = "application/json"
            elif self.path.startswith("/api/vbat"):
                body = json.dumps(state.vbat_series()).encode()
                ctype = "application/json"
            elif self.path in ("/", "/index.html"):
                body, ctype = page, "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    return Handler


def print_event(ev):
    ts = time.strftime("%H:%M:%S", time.localtime(ev["t"]))
    print(f"{ts}  IN={ev['in']:<4} OUT={ev['out']:<4} visible={ev['visible']}  "
          f"seq={ev['seq']:<3} rssi={ev['rssi']}  [{ev['kind']}]", flush=True)


def print_vbat(v):
    ts = time.strftime("%H:%M:%S", time.localtime(v["t"]))
    mv = f"{v['mv']:.0f} mV" if v["valid"] else "INVALID (~0 V at the nRF pin)"
    print(f"{ts}  VBAT={mv}  adc={v['adc']}  seq={v['seq']:<3} "
          f"rssi={v['rssi']}  [{v['why']}]", flush=True)


async def scan(state, raw):
    from bleak import BleakScanner

    def callback(device, adv):
        if raw and (adv.manufacturer_data or (adv.local_name or "").startswith("Colibry")):
            print(f"  raw {device.address} name={adv.local_name!r} rssi={adv.rssi} "
                  f"manuf={ {hex(k): bytes(v).hex() for k, v in adv.manufacturer_data.items()} }",
                  flush=True)
        p = decode(adv.manufacturer_data)
        if p is None:
            return
        kind, fields = p
        if kind == "vbat":
            v = state.update_vbat(*fields, adv.rssi, device.address)
            if v:
                print_vbat(v)
            return
        ev = state.update(*fields, adv.rssi, device.address)
        if ev:
            print_event(ev)

    print("Scanning for ColibryNPU (company 0xABAA, ids 0x54AC counts / 0x54AD VBAT) ...",
          flush=True)
    async with BleakScanner(callback):
        while True:
            await asyncio.sleep(1)


async def demo(state):
    """Fake board: heartbeat every HEARTBEAT_S with a VBAT reading 1 s later
    (falls 30 mV per minute, so the plot moves), random crossings."""
    seq, cin, cout = 0, 0, 0
    t0 = time.time()

    def fake_vbat(s, why):
        mv = 4150 - 30 * (time.time() - t0) / 60 + random.gauss(0, 4)
        adc = int(mv * 4096 / (3600 * 3.2))
        v = state.update_vbat(s, int(mv), adc, why, random.randint(-75, -50), "DEMO")
        if v:
            print_vbat(v)

    ev = state.update(seq, cin, cout, 0, -60, "DEMO")
    print_event(ev)
    vbat_due, vbat_why = time.time() + 1, "B"
    next_hb = time.time() + state.heartbeat_s
    while True:
        await asyncio.sleep(1)
        if vbat_due and time.time() >= vbat_due:
            fake_vbat(seq, vbat_why)
            vbat_due = None
        if random.random() < 0.03:          # fake brown-out: seq and counts start again
            seq, cin, cout = 0, 0, 0
            ev = state.update(seq, cin, cout, 0, -60, "DEMO")
            if ev:
                print_event(ev)
            vbat_due, vbat_why = time.time() + 1, "B"
            next_hb = time.time() + state.heartbeat_s
            continue
        crossed = random.random() < 0.15
        if crossed:
            if random.random() < 0.55:
                cin += 1
            else:
                cout += 1
        if crossed or time.time() >= next_hb:
            seq = (seq + 1) & 0xFF
            ev = state.update(seq, cin, cout, int(crossed), random.randint(-75, -50), "DEMO")
            if ev:
                print_event(ev)
            if not crossed:
                vbat_due, vbat_why = time.time() + 1, "H"
            next_hb = time.time() + state.heartbeat_s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 to open the page from other devices on the network")
    ap.add_argument("--heartbeat", type=float, default=HEARTBEAT_S,
                    help="board heartbeat in s (page says 'stale' after 2.5x)")
    ap.add_argument("--log", default=os.path.join(HERE, "edgeguard_ble_log.csv"),
                    help="CSV of every message ('' = no log)")
    ap.add_argument("--vbat-log", default=os.path.join(HERE, "edgeguard_vbat_log.csv"),
                    help="CSV of every VBAT reading, reloaded on start for the plot "
                         "(use a new file per battery test; '' = off)")
    ap.add_argument("--cutoff", type=float, default=3300,
                    help="battery 'empty' voltage in mV for the life estimate "
                         "(default 3300: LiPo near empty; CR927: 2400)")
    ap.add_argument("--fit-hours", type=float, default=6.0,
                    help="trend of the last N hours drives the life estimate")
    ap.add_argument("--vbat-scale", type=float, default=1.0,
                    help="calibration: multimeter mV / board mV (applies to plot and CSV)")
    ap.add_argument("--demo", action="store_true", help="fake counts, no Bluetooth")
    ap.add_argument("--raw", action="store_true", help="print every advertisement seen")
    args = ap.parse_args()

    if args.demo and args.vbat_log == ap.get_default("vbat_log"):
        args.vbat_log = ""            # demo readings never go into the real battery log
    state = State(args.heartbeat, args.log or None, args.vbat_log or None, args.cutoff,
                  args.fit_hours, args.vbat_scale)
    with open(os.path.join(HERE, "index.html"), "rb") as f:
        page = f.read()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, page))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Page: http://127.0.0.1:{args.port}   (Ctrl+C to stop)", flush=True)
    if args.log:
        print(f"Log:  {args.log}", flush=True)
    if args.vbat_log:
        print(f"VBAT: {args.vbat_log}   (cutoff {args.cutoff:.0f} mV)", flush=True)
    try:
        asyncio.run(demo(state) if args.demo else scan(state, args.raw))
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
