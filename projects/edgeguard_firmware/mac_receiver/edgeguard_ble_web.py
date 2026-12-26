#!/usr/bin/env python3
"""EdgeGuard BLE receiver for the Mac: people in/out on a local web page.

The nRF52832 on the Colibry Tiny Evalboard advertises as "ColibryNPU" with
manufacturer data (company 0xABAA) carrying the 8 bytes the firmware sends:

    id(2) = 0x54AC little-endian | seq(1) | in(2) | out(2) | visible(1)

The board sends on boot (B), on every counted crossing (C), on a count reset
(R) and as a heartbeat. Continuous-advertising firmware (make ... ble=cont,
edgeguard_lp5_cont_*.bin): heartbeat every 1 s, plus (S) when 'visible'
changes; the nRF advertises every 300 ms all the time -> default --heartbeat 2
("no heartbeat" after 2.5 x 2 = 5 s). Older burst firmware (lp=5): heartbeat
every 30 s, use --heartbeat 30. The UART shows
the same message as "EG_BLE <why> seq=.. in=.. out=.. visible=..".
Every message has a new seq, so this script counts a message once even though
the nRF repeats the same advertisement every advertising interval.
Every advert itself (repeats included) is printed with a ms timestamp and
counted for the link health on the page: "last advert X.X s ago" and the
longest gap over the last minute. macOS: a fresh, overlapping scanner is
started every 1.5 s (--scan-cycle) and App Nap is switched off, so adverts
keep coming with another app (Safari) in front; see scan().

Connection (default, --mode connect, 2026-12-18): macOS scanning stays bursty,
so the receiver connects to ColibryNPU and subscribes to the nRF app's GATT
characteristic 3cee0101-b206-de4e-78f1-4cf912a7ce51 (service 3cee0003-...,
read + notify). The nRF app writes every SPI bridge payload into it and
notifies it, so the notifications carry exactly the advert messages (counts
every 1 s and on each change with ble=cont, VBAT every 30 s): no firmware
change on either chip. Scanning is used only to find the board; the receiver
reconnects when the link drops or no notification arrives for
--reconnect-after s. Page: "connected" / "reconnecting"; the alarm
"connected · no data" only after max(5, 2.5 x --heartbeat) s without data.
While connected the nRF does not advertise (its app: one connection,
peripheral only), so phones / nRF Connect do not see the board meanwhile.

Battery voltage (firmware with EG_BLE_VBAT): after the boot message and
every heartbeat (burst firmware) or every 30 s (ble=cont), the board sends a second message, same company ID:

    id(2) = 0x54AD | seq(1) | vbat_mv(2) | adc(2, signed) | why(1, 'H'/'B')

Firmware built with ble_fps=1 sends why 'h'/'b' (lower case) instead: then the
adc field is the board's processed frame rate x100 since the previous VBAT
message (~30 s, board clock), shown on the page as "Board FPS"; the voltage is
the board's own vbat_mv.

seq is the seq of the counts message it belongs to. Each new reading goes to
a separate CSV (--vbat-log) and onto the voltage plot on the page. The plot
and the battery-life estimate reload that CSV on start, so the receiver can
be restarted during a long test: use a new --vbat-log file for each battery.

    python3 edgeguard_ble_web.py            # connect + page at http://127.0.0.1:8080
    python3 edgeguard_ble_web.py --mode scan   # adverts only (no connection)
    python3 edgeguard_ble_web.py --demo     # no Bluetooth: fake counts (page test)
    python3 edgeguard_ble_web.py --raw      # also print every advertisement seen
    python3 edgeguard_ble_web.py --quiet    # no line per advert, only new messages
    python3 edgeguard_ble_web.py --heartbeat 30 --vbat-log lipo_test1.csv

Power panel: type the multimeter current (mA, at the battery) and the battery
voltage (V); the page shows P = V x I, the 5 mW / 2 mW limits and the life of
a --battery-mah battery (capacity / current), next to the firmware's
--est-mw estimate. Save appends the reading with a timestamp to --power-log.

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
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

COMPANY_ID = 0xABAA
DEMO_ID = 0x54AC
VBAT_ID = 0x54AD
MAX_PLOT_POINTS = 1500
RESTART_MERGE_S = 5
VBAT_MIN_VALID_MV = 1000
HEARTBEAT_S = 2.0           # ble=cont firmware: heartbeat every 1 s (EG_BLE_CONT_HEARTBEAT_MS)
SCAN_CYCLE_S = 1.5          # start a fresh scanner this often (macOS, see scan())
ADV_WINDOW_S = 60.0         # "max gap" on the page: over the last minute
# GATT (nRF app, components_drivers/NRF52832/APP_COMMON_MODULES/src/ble/ble_funcs.c):
# vendor base 3cee0000-b206-de4e-78f1-4cf912a7ce51; service 0x0003; one
# characteristic 0x0101 "demo data": read + notify, no write, 8 bytes. The nRF
# app sets it to every SPI bridge (0x9B) payload and notifies it when a
# client has enabled notifications: the same messages as the adverts.
SERVICE_UUID = "3cee0003-b206-de4e-78f1-4cf912a7ce51"
DATA_CHAR_UUID = "3cee0101-b206-de4e-78f1-4cf912a7ce51"
BOARD_NAME = "ColibryNPU"
RECONNECT_AFTER_S = 15.0    # connected but no notification this long: reconnect
HERE = os.path.dirname(os.path.abspath(__file__))


def decode(manufacturer_data):
    """bleak manufacturer_data {company: bytes} ->
    ("counts", (seq, in, out, visible)) or ("vbat", (seq, vbat_mv, adc, why)) or None.
    bleak strips the 2 company-ID bytes, so the payload starts with the id."""
    data = manufacturer_data.get(COMPANY_ID)
    return None if data is None else decode_payload(data)


def decode_payload(data):
    """The 8 bytes the Colibry sends over SPI (id first): the advert payload
    and, byte for byte, the value of the GATT characteristic DATA_CHAR_UUID."""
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
        # Every EdgeGuard advert, repeats included (note_advert): the link
        # health on the page ("last advert X.X s ago", max gap last minute).
        self.adv_times = deque()      # unix times, last ADV_WINDOW_S + one before
        self.adv_last = None
        self.adv_total = 0
        self.adv_max_gap_all = 0.0
        self.seq_gaps = 0             # messages missed between two received ones
        self.gaps = []                # recent gaps between messages, s
        self.events = []              # newest first
        self.scan_info = {}           # scanner rotation status, for the page
        # Connection (--mode connect). conn: "off" (scan mode), "searching",
        # "connecting", "connected"; ever_connected tells "reconnecting" apart.
        self.conn = "off"
        self.conn_since = None
        self.ever_connected = False
        self.n_connects = 0
        self.n_drops = 0
        self.conn_address = ""
        self.conn_note = ""           # last connection error/reason, for the page
        self.rx_by_src = {"notify": 0, "advert": 0, "read": 0}
        self.last_rx_src = None
        self.last_notify = None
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
        self.board_fps = None         # ble_fps=1 firmware: processed fps over the last ~30 s
        self.board_fps_t = None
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

    def set_conn(self, conn, address=None, note=None):
        with self.lock:
            if conn == "connected" and self.conn != "connected":
                self.n_connects += 1
                self.ever_connected = True
            if self.conn == "connected" and conn != "connected":
                self.n_drops += 1
            if conn != self.conn:
                self.conn_since = time.time()
            self.conn = conn
            if address is not None:
                self.conn_address = address
            if note is not None:
                self.conn_note = note

    def note_advert(self, now=None, source="advert"):
        """Record one EdgeGuard message as received (advert, notification or
        read; repeats included). Returns the gap to the previous one in s
        (None for the first)."""
        now = time.time() if now is None else now
        with self.lock:
            self.rx_by_src[source] = self.rx_by_src.get(source, 0) + 1
            self.last_rx_src = source
            if source == "notify":
                self.last_notify = now
            gap = None if self.adv_last is None else now - self.adv_last
            if gap is not None:
                self.adv_max_gap_all = max(self.adv_max_gap_all, gap)
            self.adv_last = now
            self.adv_total += 1
            self.adv_times.append(now)
            # keep one advert older than the window: the gap that crosses
            # into the window still counts
            while len(self.adv_times) > 2 and self.adv_times[1] < now - ADV_WINDOW_S:
                self.adv_times.popleft()
            return gap

    def advert_stats(self, now=None):
        """Caller holds the lock or does not care. Last advert age, max gap
        over the last ADV_WINDOW_S (the open gap since the last advert
        included), adverts and rate in that window."""
        now = time.time() if now is None else now
        t = list(self.adv_times)
        if not t:
            return {"adv_age": None, "adv_max_gap": None, "adv_n_window": 0,
                    "adv_rate": 0.0, "adv_window_s": 0.0, "adv_total": self.adv_total,
                    "adv_max_gap_all": None}
        lo = now - ADV_WINDOW_S
        gaps = [b - a for a, b in zip(t, t[1:]) if b >= lo]
        gaps.append(now - t[-1])      # still open
        inside = [x for x in t if x >= lo]
        span = min(ADV_WINDOW_S, now - t[0]) if t[0] >= lo else ADV_WINDOW_S
        return {"adv_age": now - t[-1], "adv_max_gap": max(gaps),
                "adv_n_window": len(inside),
                "adv_rate": len(inside) / span if span > 0 else 0.0,
                "adv_window_s": span, "adv_total": self.adv_total,
                "adv_max_gap_all": max(self.adv_max_gap_all, now - t[-1])}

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
            if why in ("b", "h"):        # ble_fps=1: adc carries fps x100
                if adc > 0:
                    self.board_fps, self.board_fps_t = adc / 100.0, now
                why, adc = why.upper(), 0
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
                         "adc": adc, "why": why, "rssi": rssi, "valid": valid,
                         "board_fps": self.board_fps}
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
            rx_age = None if self.adv_last is None else now - self.adv_last
            stale_s = max(5.0, 2.5 * self.heartbeat_s)
            if self.conn == "connected":
                # data age counts from the connection at the latest: no alarm
                # in the first seconds of a new connection
                since = rx_age if rx_age is not None else now - self.conn_since
                link = "connected" if min(since, now - self.conn_since) <= stale_s else "nodata"
            elif self.conn in ("searching", "connecting"):
                link = "reconnecting" if self.ever_connected else "searching"
            elif age is None:                 # scan mode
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
                    "board_fps": self.board_fps,
                    "board_fps_age": None if self.board_fps_t is None else now - self.board_fps_t,
                    "vbat_invalid": self.vbat_invalid,
                    "vbat_summary": self.vbat_summary(), "cutoff_mv": self.cutoff_mv,
                    "fit_hours": self.fit_hours, "vbat_scale": self.vbat_scale,
                    "vbat_log": os.path.basename(self.vbat_log_path or ""),
                    "restarts": [{"t": t, "how": h} for t, h in self.restarts[-10:]],
                    "n_restarts": len(self.restarts), "scan": dict(self.scan_info),
                    "conn": self.conn, "conn_age": None if self.conn_since is None
                    else now - self.conn_since, "n_connects": self.n_connects,
                    "n_drops": self.n_drops, "conn_address": self.conn_address,
                    "conn_note": self.conn_note, "rx_by_src": dict(self.rx_by_src),
                    "last_rx_src": self.last_rx_src, "stale_s": stale_s,
                    **self.advert_stats(now)}


POWER_LIMITS_MW = (5.0, 2.0)  # ASYGN targets: under 5 mW, stretch goal under 2 mW
POWER_FIELDS = ["time", "unix", "current_ma", "voltage_v", "power_mw", "under_5mw", "under_2mw",
                "life_h", "battery_mah", "est_mw", "firmware"]


def power_row(ma, v, battery_mah, est_mw, firmware, t=None):
    """One multimeter reading: P = V x I; life = capacity / I (current at the battery)."""
    t = time.time() if t is None else t
    mw = v * ma
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)), "unix": round(t, 1),
            "current_ma": ma, "voltage_v": v, "power_mw": round(mw, 4),
            "under_5mw": int(mw < POWER_LIMITS_MW[0]), "under_2mw": int(mw < POWER_LIMITS_MW[1]),
            "life_h": round(battery_mah / ma, 1), "battery_mah": battery_mah,
            "est_mw": est_mw, "firmware": firmware}


class PowerLog:
    """Multimeter readings typed on the page (Power panel), appended to a CSV
    (--power-log) and reloaded on start for the table of saved readings."""

    def __init__(self, path, battery_mah, est_mw, firmware):
        self.lock = threading.Lock()
        self.path, self.battery_mah, self.est_mw, self.firmware = path, battery_mah, est_mw, firmware
        self.rows = []
        if path and os.path.exists(path):
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        self.rows.append({**r, "unix": float(r["unix"]),
                                          "current_ma": float(r["current_ma"]),
                                          "voltage_v": float(r["voltage_v"]),
                                          "power_mw": float(r["power_mw"])})
                    except (KeyError, TypeError, ValueError):
                        pass

    def add(self, ma, v):
        row = power_row(ma, v, self.battery_mah, self.est_mw, self.firmware)
        with self.lock:
            if self.path:
                new = not os.path.exists(self.path) or os.path.getsize(self.path) == 0
                with open(self.path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=POWER_FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
            self.rows.append(row)
        return row

    def info(self):
        with self.lock:
            return {"battery_mah": self.battery_mah, "est_mw": self.est_mw,
                    "firmware": self.firmware, "limits_mw": list(POWER_LIMITS_MW),
                    "log": os.path.basename(self.path or ""), "rows": self.rows[-20:][::-1]}


def parse_power(body):
    """{"ma": .., "v": ..} -> (mA, V), or an error string."""
    try:
        d = json.loads(body or b"{}")
        ma, v = float(d["ma"]), float(d["v"])
    except (ValueError, TypeError, KeyError):
        return "send JSON {\"ma\": number, \"v\": number}"
    if not (math.isfinite(ma) and 0 < ma <= 1000):
        return "current must be > 0 and <= 1000 mA"
    if not (math.isfinite(v) and 0 < v <= 10):
        return "voltage must be > 0 and <= 10 V"
    return ma, v


def make_handler(state, page, power):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/state"):
                body = json.dumps(state.snapshot()).encode()
                ctype = "application/json"
            elif self.path.startswith("/api/vbat"):
                body = json.dumps(state.vbat_series()).encode()
                ctype = "application/json"
            elif self.path.startswith("/api/power"):
                body = json.dumps(power.info()).encode()
                ctype = "application/json"
            elif self.path in ("/", "/index.html"):
                body, ctype = page, "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self._send(200, body, ctype)

        def do_POST(self):
            if not self.path.startswith("/api/power"):
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length") or 0)
            got = parse_power(self.rfile.read(min(n, 4096)))
            if isinstance(got, str):
                self._send(400, json.dumps({"error": got}).encode())
                return
            row = power.add(*got)
            print(f"POWER {row['current_ma']} mA x {row['voltage_v']} V = {row['power_mw']:.3f} mW"
                  f" -> {power.path or '(no log)'}", flush=True)
            self._send(200, json.dumps({"row": row, **power.info()}).encode())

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
    fps = f"  board_fps={v['board_fps']:.2f}" if v.get("board_fps") is not None else ""
    print(f"{ts}  VBAT={mv}  adc={v['adc']}  seq={v['seq']:<3} "
          f"rssi={v['rssi']}  [{v['why']}]{fps}", flush=True)


def ts_ms(t):
    return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"


def print_advert(now, gap, kind, fields, rssi, new, scanner_no, tag="ADV"):
    """One line per EdgeGuard message received (advert or notification), repeats included."""
    g = "  first " if gap is None else f"+{gap:5.2f}s"
    if kind == "counts":
        what = f"seq={fields[0]:<3} in={fields[1]} out={fields[2]} vis={fields[3]}"
    else:
        what = f"VBAT seq={fields[0]:<3} adc={fields[2]}"
    where = f"s#{scanner_no}" if tag == "ADV" else "conn"
    print(f"{ts_ms(now)} {tag} {g} {what:<34} rssi={str(rssi):<4} "
          f"{'new' if new else 'rep'} {where}", flush=True)


def handle_payload(state, data, source, rssi, address, quiet=False, scanner_no=0):
    """One received message (advert payload, notification or read value) ->
    state, log and console. Returns the decoded (kind, fields) or None."""
    p = decode_payload(data)
    if p is None:
        return None
    now = time.time()
    gap = state.note_advert(now, source)      # every message, repeats included
    kind, fields = p
    if kind == "vbat":
        v = state.update_vbat(*fields, rssi, address)
    else:
        v = state.update(*fields, rssi, address)
    if not quiet:
        tag = {"advert": "ADV", "notify": "NTF", "read": "RD "}.get(source, source)
        print_advert(now, gap, kind, fields, rssi, v is not None, scanner_no, tag)
    if v:
        (print_vbat if kind == "vbat" else print_event)(v)
    return p


def is_board(device, adv, address=None):
    if address:
        return device.address.lower() == address.lower()
    return (COMPANY_ID in (adv.manufacturer_data or {})
            or (adv.local_name or device.name or "").startswith(BOARD_NAME))


async def find_board(state, address=None, scan_cycle=SCAN_CYCLE_S, quiet=False, raw=False):
    """Fresh scanner every scan_cycle s (macOS reports a device mostly right
    after a scan starts) until the board shows up. Its adverts on the way
    are data too (fallback). Returns the BLEDevice."""
    from bleak import BleakScanner
    loop = asyncio.get_running_loop()
    found = loop.create_future()
    no = [0]

    def on_advert(device, adv):
        if raw and (adv.manufacturer_data or (adv.local_name or "").startswith("Colibry")):
            print(f"  raw {device.address} name={adv.local_name!r} rssi={adv.rssi} manuf="
                  f"{ {hex(k): bytes(v).hex() for k, v in adv.manufacturer_data.items()} }",
                  flush=True)
        if not is_board(device, adv, address):
            return
        md = (adv.manufacturer_data or {}).get(COMPANY_ID)
        if md is not None:
            handle_payload(state, md, "advert", adv.rssi, device.address, quiet, no[0])
        if not found.done():
            found.set_result(device)

    while True:
        no[0] += 1
        sc = BleakScanner(on_advert)
        try:
            await asyncio.wait_for(sc.start(), 10)
            enable_mac_duplicates(sc)
            try:
                return await asyncio.wait_for(asyncio.shield(found), max(scan_cycle, 1.0))
            except asyncio.TimeoutError:
                pass
        except Exception as e:                    # noqa: BLE001
            print(f"{ts_ms(time.time())}  scan failed: {e!r}", flush=True)
            await asyncio.sleep(1)
        finally:
            try:
                await asyncio.wait_for(sc.stop(), 3)
            except Exception:                     # noqa: BLE001
                pass


async def connect_loop(state, address=None, scan_cycle=SCAN_CYCLE_S, quiet=False, raw=False,
                       reconnect_after=RECONNECT_AFTER_S):
    """Connect to ColibryNPU, subscribe to DATA_CHAR_UUID notifications,
    reconnect whenever the link drops or goes quiet. Scanning only to find
    the board (and its adverts count as data until connected).
    Note: the nRF app stops advertising while a client is connected (one
    connection, peripheral only), so nobody else sees adverts meanwhile."""
    from bleak import BleakClient
    loop = asyncio.get_running_loop()
    print(f"Connection mode: find {address or BOARD_NAME}, subscribe to {DATA_CHAR_UUID}", flush=True)
    while True:
        state.set_conn("searching")
        device = await find_board(state, address, scan_cycle, quiet, raw)
        state.set_conn("connecting", device.address)
        print(f"{ts_ms(time.time())}  connecting to {device.name or BOARD_NAME} {device.address} ...",
              flush=True)
        dropped = asyncio.Event()
        reason = "?"

        def on_disconnect(_client):
            loop.call_soon_threadsafe(dropped.set)

        def on_notify(_sender, data):
            handle_payload(state, data, "notify", None, device.address, quiet)

        try:
            async with BleakClient(device, disconnected_callback=on_disconnect,
                                   timeout=15) as client:
                char = client.services.get_characteristic(DATA_CHAR_UUID)
                if char is None:
                    raise RuntimeError(f"characteristic {DATA_CHAR_UUID} not on this board "
                                       "(other nRF app?)")
                await client.start_notify(char, on_notify)
                state.set_conn("connected", device.address)
                print(f"{ts_ms(time.time())}  CONNECTED, notifications on", flush=True)
                try:                              # current value at once
                    handle_payload(state, await client.read_gatt_char(char), "read",
                                   None, device.address, quiet)
                except Exception as e:            # noqa: BLE001
                    print(f"  read failed: {e!r}", flush=True)
                t_conn = time.time()
                while not dropped.is_set():
                    try:
                        await asyncio.wait_for(dropped.wait(), 1.0)
                    except asyncio.TimeoutError:
                        pass
                    quiet_s = time.time() - max(state.last_notify or 0, t_conn)
                    if quiet_s > reconnect_after:
                        reason = f"no notification for {quiet_s:.0f} s"
                        break
                else:
                    reason = "link dropped"
        except Exception as e:                    # noqa: BLE001
            reason = f"{type(e).__name__}: {e}"
        state.set_conn("searching", note=reason)
        print(f"{ts_ms(time.time())}  DISCONNECTED ({reason}): reconnecting", flush=True)
        await asyncio.sleep(0.5)


async def stats_loop(state, every=30.0):
    """Console summary: messages per source and the longest gap."""
    while True:
        await asyncio.sleep(every)
        with state.lock:
            a = state.advert_stats()
            gap = "-" if a["adv_max_gap"] is None else f"{a['adv_max_gap']:.2f}"
            print(f"{ts_ms(time.time())}  link {state.conn}: {state.n_connects} connects, "
                  f"{state.n_drops} drops; received {state.rx_by_src}; last min: "
                  f"{a['adv_n_window']} msgs, max gap {gap} s", flush=True)


async def scan(state, raw, scan_cycle=SCAN_CYCLE_S, quiet=False):
    """Keep a BLE scan running all the time and hand every EdgeGuard advert to state.

    macOS/CoreBluetooth: bleak starts its scan without AllowDuplicates, and
    CoreBluetooth then reports the board for a few seconds after the scan
    starts and (almost) nothing later, even though the board advertises every
    300 ms; worse with the terminal in the background (Safari in front).
    Stopping and starting the same scanner does not help (same
    CBCentralManager), a freshly built scanner does. So, every scan_cycle s:
      1. build a NEW BleakScanner (new CBCentralManager) and start it,
         re-issued with CBCentralManagerScanOptionAllowDuplicatesKey,
      2. only then stop the previous one: the scans overlap, one is always on.
    App Nap is switched off for this process (see prevent_app_nap), so the
    1.5 s timer keeps firing with Safari in front.
    scan_cycle 0: one scan for ever (Linux/BlueZ, DuplicateData on)."""
    from bleak import BleakScanner
    kwargs = {"bluez": {"filters": {"DuplicateData": True}}}
    stats = {"n": 0, "t0": time.time(), "max_gap": 0.0, "last": None, "cycles": 0,
             "fail": 0, "dup": None}
    counter = [0]

    def make_callback(no):
        def on_advert(device, adv):
            if raw and (adv.manufacturer_data or (adv.local_name or "").startswith("Colibry")):
                print(f"  raw {device.address} name={adv.local_name!r} rssi={adv.rssi} manuf="
                      f"{ {hex(k): bytes(v).hex() for k, v in adv.manufacturer_data.items()} }",
                      flush=True)
            md = (adv.manufacturer_data or {}).get(COMPANY_ID)
            if md is None or handle_payload(state, md, "advert", adv.rssi, device.address,
                                            quiet, no) is None:
                return
            now = time.time()
            if stats["last"] is not None:
                stats["max_gap"] = max(stats["max_gap"], now - stats["last"])
            stats["last"] = now
            stats["n"] += 1
        return on_advert

    async def start_new():
        nonlocal kwargs
        counter[0] += 1
        no = counter[0]
        try:
            sc = BleakScanner(make_callback(no), **kwargs)
        except TypeError:                         # older bleak without backend arguments
            kwargs = {}
            sc = BleakScanner(make_callback(no))
        await asyncio.wait_for(sc.start(), 10)
        dup = enable_mac_duplicates(sc)
        if dup != stats["dup"]:
            stats["dup"] = dup
            if dup is not None:
                print(f"macOS AllowDuplicates: {'on' if dup else 'NOT available'}", flush=True)
        return sc, no

    async def stop(sc):
        try:
            await asyncio.wait_for(sc.stop(), 3)
        except Exception as e:                    # noqa: BLE001
            print(f"{ts_ms(time.time())}  scanner stop failed: {e!r}", flush=True)

    print("Scanning for ColibryNPU (company 0xABAA, ids 0x54AC counts / 0x54AD VBAT), "
          + (f"fresh scanner every {scan_cycle:g} s (overlapping)" if scan_cycle > 0
             else "one continuous scan"), flush=True)
    current = None
    while True:
        t_cycle = time.time()
        if current is None or scan_cycle > 0:
            try:
                new = await start_new()
            except Exception as e:                # noqa: BLE001 (old scan keeps running)
                stats["fail"] += 1
                print(f"{ts_ms(time.time())}  scanner start failed: {e!r}", flush=True)
                await asyncio.sleep(0.5)
                continue
            old, current = current, new
            if old is not None:
                await stop(old[0])                # after the new one is running
            stats["cycles"] += 1
            state.scan_info = {"scanner": current[1], "cycle_s": scan_cycle,
                               "dup": stats["dup"], "fail": stats["fail"],
                               "t": time.time()}
        now = time.time()
        if now - stats["t0"] >= 30:
            el = now - stats["t0"]
            open_gap = now - stats["last"] if stats["last"] else el
            print(f"{ts_ms(now)}  EdgeGuard adverts: {stats['n']} in {el:.0f} s "
                  f"({stats['n'] / el:.1f}/s), longest gap {max(stats['max_gap'], open_gap):.2f} s, "
                  f"{stats['cycles']} scanner starts, {stats['fail']} failed", flush=True)
            stats.update(n=0, t0=now, max_gap=0.0, cycles=0)
        await asyncio.sleep(max(0.05, (scan_cycle if scan_cycle > 0 else 1.0)
                                - (time.time() - t_cycle)))


def prevent_app_nap():
    """macOS: tell the system this process does latency-critical, user-initiated
    work, so App Nap does not throttle its timers and Bluetooth while another
    app (Safari) is in front. Returns the activity token (keep it) or None."""
    if sys.platform != "darwin":
        return None
    try:
        from Foundation import NSProcessInfo
        user_initiated, latency_critical = 0x00FFFFFF, 0xFF00000000
        token = NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
            user_initiated | latency_critical, "EdgeGuard BLE receiver: continuous scan")
        print("App Nap: off for this process", flush=True)
        return token
    except Exception as e:            # noqa: BLE001
        print(f"App Nap: could not switch off ({e!r})", flush=True)
        return None


def enable_mac_duplicates(scanner):
    """macOS only: re-issue the running scan with AllowDuplicates on bleak's
    CBCentralManager. True if done, False if not possible, None off macOS."""
    if sys.platform != "darwin":
        return None
    try:
        from CoreBluetooth import CBCentralManagerScanOptionAllowDuplicatesKey as dup_key
    except Exception:                 # noqa: BLE001
        dup_key = "kCBScanOptionAllowDuplicates"
    for path in (("_backend", "_manager", "central_manager"),
                 ("_backend", "_manager", "_central_manager")):
        obj = scanner
        try:
            for name in path:
                obj = getattr(obj, name)
        except AttributeError:
            continue
        try:
            obj.scanForPeripheralsWithServices_options_(None, {dup_key: True})
            return True
        except Exception:             # noqa: BLE001
            return False
    return False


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

    state.set_conn("connected", "DEMO")        # page: the connection states
    ev = state.update(seq, cin, cout, 0, -60, "DEMO")
    print_event(ev)
    vbat_due, vbat_why = time.time() + 1, "B"
    next_hb = time.time() + state.heartbeat_s
    while True:
        for _ in range(3):                  # adverts every ~0.33 s (gap stats on the page)
            await asyncio.sleep(1 / 3)
            state.note_advert(source="notify")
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


async def run_with_stats(state, job, stats):
    if not stats:
        return await job
    await asyncio.gather(job, stats_loop(state))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 to open the page from other devices on the network")
    ap.add_argument("--heartbeat", type=float, default=HEARTBEAT_S,
                    help="board heartbeat in s: 'no data' alarm after max(5, 2.5x) s")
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
    ap.add_argument("--power-log", default=os.path.join(HERE, "power_log.csv"),
                    help="CSV of the multimeter readings saved on the page's Power panel ('' = off)")
    ap.add_argument("--battery-mah", type=float, default=2000,
                    help="battery capacity for the Power panel's life estimate")
    ap.add_argument("--est-mw", type=float, default=1.4,
                    help="firmware's estimated power in mW, shown as 'estimated' "
                         "(1.4: lp5_cont_f15_idle15, docs/POWER.md)")
    ap.add_argument("--firmware", default="lp5_cont_f15_idle15_aidge_v2_official",
                    help="firmware name written with each Power reading in the CSV")
    ap.add_argument("--demo", action="store_true", help="fake counts, no Bluetooth")
    ap.add_argument("--raw", action="store_true", help="print every advertisement seen")
    ap.add_argument("--scan-cycle", type=float, default=SCAN_CYCLE_S if sys.platform == "darwin" else 0,
                    help="start a fresh, overlapping BLE scanner every N s (default 1.5 on macOS, "
                         "which filters repeated adverts; 0 = one continuous scan)")
    ap.add_argument("--quiet", action="store_true",
                    help="do not print a line per advert/notification (only new messages)")
    ap.add_argument("--mode", choices=("connect", "scan"), default="connect",
                    help="connect (default): GATT connection + notifications, scanning only "
                         "to find the board; scan: adverts only (the board stays visible to "
                         "other scanners)")
    ap.add_argument("--address", default=None,
                    help="only this board (bleak address: a UUID on macOS, the MAC on Linux); "
                         "default: the first ColibryNPU / company 0xABAA")
    ap.add_argument("--reconnect-after", type=float, default=RECONNECT_AFTER_S,
                    help="connected but no notification for N s: drop and reconnect")
    args = ap.parse_args()

    if args.demo and args.vbat_log == ap.get_default("vbat_log"):
        args.vbat_log = ""            # demo readings never go into the real battery log
    if args.demo and args.power_log == ap.get_default("power_log"):
        args.power_log = ""           # page tests in demo mode don't go into the real power log
    state = State(args.heartbeat, args.log or None, args.vbat_log or None, args.cutoff,
                  args.fit_hours, args.vbat_scale)
    with open(os.path.join(HERE, "index.html"), "rb") as f:
        page = f.read()
    power = PowerLog(args.power_log or None, args.battery_mah, args.est_mw, args.firmware)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, page, power))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Page: http://127.0.0.1:{args.port}   (Ctrl+C to stop)", flush=True)
    if args.log:
        print(f"Log:  {args.log}", flush=True)
    if args.vbat_log:
        print(f"VBAT: {args.vbat_log}   (cutoff {args.cutoff:.0f} mV)", flush=True)
    if args.power_log:
        print(f"Power: {args.power_log}", flush=True)
    try:
        nap_token = None if args.demo else prevent_app_nap()   # noqa: F841 (kept alive)
        if args.demo:
            job = demo(state)
        elif args.mode == "scan":
            job = scan(state, args.raw, args.scan_cycle, args.quiet)
        else:
            cycle = args.scan_cycle or SCAN_CYCLE_S
            job = connect_loop(state, args.address, cycle, args.quiet, args.raw,
                               args.reconnect_after)
        asyncio.run(run_with_stats(state, job, not args.demo and args.mode == "connect"))
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
