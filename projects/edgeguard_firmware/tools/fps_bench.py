#!/usr/bin/env python3
"""Measure the board's frame rate, frame health and preview speed (run mode).

Needs the firmware with EG_CMD_SET_FPS and the 6 -> 11 preview protocol.
Run in the VM (FTDI needs root), with live_web.py stopped:

    sudo ~/colibry-flash-env/bin/python tools/fps_bench.py

1. SPIS read speed: one frame copy is read with the SDK's 4-word transfers
   and with bigger transfers (and higher SPI clocks with --freqs); every
   candidate must return identical bytes. The fastest good one is used below.
2. For each camera frame rate (--fps): set it over SPIS, let auto-exposure
   settle, then
   a. preview OFF: board fps from the 'F' line numbers on the UART, frames
      skipped as possibly cut, input-loader overflows, ISP size errors, late
      readouts, camera frames not processed, mean brightness (whole / top /
      middle / bottom 10 rows) from the EG_FRAME lines;
   b. preview ON (continuous non-blocking downloads): the same board numbers
      plus the preview frame rate; one PNG per fps is saved.
3. The camera is set back to --restore-fps.

Results: table on screen, bench_runs/<time>/results.json + PNGs.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spis_fast as F                                   # noqa: E402
from eg_uart import clean_line, parse_line, parse_stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

class Uart(threading.Thread):
    def __init__(self, dev):
        super().__init__(daemon=True)
        self.ser = F.open_uart(dev)
        self.lines = []                     # (t, cleaned line)
        self.lock = threading.Lock()

    def run(self):
        buf = b""
        while True:
            chunk = self.ser.read(4096)
            now = time.time()
            buf += chunk
            *lines, buf = buf.split(b"\n")
            with self.lock:
                self.lines += [(now, clean_line(x)) for x in lines]

    def since(self, t0, t1=None):
        with self.lock:
            return [(t, l) for t, l in self.lines if t >= t0 and (t1 is None or t <= t1)]

    def wait_for(self, pattern, t0, timeout):
        end = time.time() + timeout
        while time.time() < end:
            for t, l in self.since(t0):
                if re.search(pattern, l):
                    return l
            time.sleep(0.05)
        return None


def board_numbers(lines):
    """Board fps from 'F' frame numbers (robust to lost lines) + EG_FRAME deltas."""
    fr = []
    for t, l in lines:
        p = parse_line(l)
        if p and p[0] == "F":
            fr.append((t, p[1]["frame"]))
    out = {"f_lines": len(fr)}
    if len(fr) >= 2:
        # frame numbers only ever increase by small steps; drop corrupted outliers
        fr = [x for i, x in enumerate(fr) if i == 0 or 0 < x[1] - fr[i - 1][1] < 50] or fr
        span = fr[-1][0] - fr[0][0]
        out["board_fps"] = round((fr[-1][1] - fr[0][1]) / span, 2) if span > 0 else None
    st = [x for x in (parse_stats(l) for _, l in lines) if x]
    if len(st) >= 2:
        a, b = st[0], st[-1]
        for k in ("cam_missed", "skipped", "ovf", "sizeerr", "late"):
            out[k] = b[k] - a[k]
        out["frames_counted"] = b["frame"] - a["frame"]
    if st:
        for k in ("mean", "top", "mid", "bot"):
            out[k] = round(float(np.median([s[k] for s in st])), 1)
    out["skip_lines"] = sum(1 for _, l in lines if l.startswith("EG_SKIP"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sdk", default=os.path.expanduser("~nagaraju/colibryNPU_SDK"))
    ap.add_argument("--uart", default=F.UART_URL, help="board UART (pyftdi URL or /dev/tty...)")
    ap.add_argument("--p", default=None, help="FTDI URL (default: auto)")
    ap.add_argument("--fps", default="2,4,5,6,8", help="camera frame rates to test")
    ap.add_argument("--settle", type=float, default=4.0, help="s after an fps change (auto-exposure)")
    ap.add_argument("--measure", type=float, default=20.0, help="s per fps with the preview off")
    ap.add_argument("--preview", type=float, default=10.0, help="s per fps with the preview on (0 = skip)")
    ap.add_argument("--freqs", default="10", help="SPI clocks to try for bursts in MHz, e.g. 10,15,20,30")
    ap.add_argument("--restore-fps", type=int, default=8, help="camera fps to leave the board at")
    ap.add_argument("--out", type=Path, default=ROOT / "bench_runs", help="results folder")
    args = ap.parse_args()

    out_dir = args.out / time.strftime("%Y%m%d_%H%M%S")
    new_dirs = [d for d in (args.out, out_dir) if not d.exists()]
    out_dir.mkdir(parents=True, exist_ok=True)
    intf = F.connect(args.sdk, p=args.p)      # SPIS first, then the UART
    uart = Uart(args.uart)
    uart.start()
    pv = F.Preview(intf)
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "spis": None, "fps": []}

    try:
        print("\n== 1. SPIS read speed (one frame copy, board keeps running)")
        if not pv.wait_frame(timeout=3.0):
            pv.release()
            sys.exit("The board did not answer MSG_WAIT_IMAGE_COPY: flash the new firmware (run mode).")
        addr = intf.mmap_read(F.SCU_CORE_MSG2)
        freqs = tuple(float(f) * 1e6 for f in args.freqs.split(","))
        best, rows = F.autotune(intf, addr, freqs=freqs)
        pv.chunk, pv.freq = best[1], best[0]
        print(f"  -> using {best[0] / 1e6:.0f} MHz, {best[1]} words/transfer: {best[2] * 1000:.1f} ms per frame "
              f"(SDK: {rows[0]['seconds'] * 1000:.0f} ms)")
        res["spis"] = {"best": {"freq": best[0], "chunk": best[1], "seconds": best[2]}, "rows": rows}
        pv.release()

        print("\n== 2. Frame rate sweep")
        for fps in [int(x) for x in args.fps.split(",")]:
            t0 = time.time()
            pv.send_command(F.EG_CMD_SET_FPS | fps)
            ack = uart.wait_for(rf"EG_FPS_SET {fps}\b", t0, 6.0)
            if not ack:
                print(f"  {fps} fps: no EG_FPS_SET echo on the UART (is the board in run mode?)")
            time.sleep(args.settle)
            t1 = time.time()
            time.sleep(args.measure)
            off = board_numbers(uart.since(t1, time.time()))
            row = {"fps": fps, "ack": ack, "preview_off": off}
            print(f"  {fps} fps, preview off: {off}")
            if args.preview > 0:
                t2, n, last_img, fnos = time.time(), 0, None, []
                pv.request()
                while time.time() - t2 < args.preview:
                    if pv.ready():
                        raw, fno = pv.fetch()
                        pv.request()
                        last_img, n = F.descramble(raw), n + 1
                        fnos.append(fno)
                    else:
                        time.sleep(0.002)
                t3 = time.time()
                pv.release()
                on = board_numbers(uart.since(t2, t3))
                on["preview_fps"] = round(n / (t3 - t2), 2)
                on["preview_frames_skipped_by_pc"] = int(sum(max(0, b - a - 1) for a, b in zip(fnos, fnos[1:])))
                if last_img is not None:
                    from PIL import Image
                    Image.fromarray(last_img, mode="L").save(out_dir / f"fps{fps}.png")
                    on["png_mean"] = round(float(last_img.mean()), 1)
                    on["png_top_mid_bot"] = [round(float(last_img[a:a + 10].mean()), 1) for a in (0, 55, 110)]
                row["preview_on"] = on
                print(f"  {fps} fps, preview on : {on}")
            res["fps"].append(row)
    finally:
        pv.send_command(F.EG_CMD_SET_FPS | args.restore_fps)
        time.sleep(0.6)
        pv.release()
        uart.ser.close()                 # pyftdi UART before the SPI port (libusb teardown)
        F.close(intf)
        (out_dir / "results.json").write_text(json.dumps(res, indent=1))
        with open(out_dir / "uart.log", "w") as f:
            f.writelines(f"{t:.3f} {l}\n" for t, l in uart.since(0))
        if os.environ.get("SUDO_UID"):                      # files readable by the normal user
            for p in [*new_dirs, *out_dir.iterdir()]:   # incl. a parent created here
                os.chown(p, int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))

    print("\n== Summary")
    print(f"{'cam fps':>7} {'board fps':>9} {'skipped':>7} {'ovf':>4} {'late':>4} {'cam missed':>10} "
          f"{'mean top/mid/bot':>18} | {'w/ preview: board':>17} {'preview':>7} {'skipped':>7}")
    for r in res["fps"]:
        o, p = r["preview_off"], r.get("preview_on", {})
        mm = f"{o.get('mean', '-')} {o.get('top', '-')}/{o.get('mid', '-')}/{o.get('bot', '-')}"
        print(f"{r['fps']:>7} {o.get('board_fps', '-')!s:>9} {o.get('skipped', '-')!s:>7} {o.get('ovf', '-')!s:>4} "
              f"{o.get('late', '-')!s:>4} {o.get('cam_missed', '-')!s:>10} {mm:>18} | "
              f"{p.get('board_fps', '-')!s:>17} {p.get('preview_fps', '-')!s:>7} {p.get('skipped', '-')!s:>7}")
    print(f"\nSaved {out_dir}")


if __name__ == "__main__":
    main()
