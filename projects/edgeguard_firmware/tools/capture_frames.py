#!/usr/bin/env python3
"""Save camera frames from the running Colibry board as PNG files.

Roadmap step 2 (image stream + dataset enrichment). Works with the EdgeGuard
firmware in any mode, and with the vendor 40_video_numbers_ble firmware: both
use the same SCU_CORE_MSG_0 handshake. Unlike the vendor stream_img_spi.py it
needs no display (works over SSH / in the VM) and writes images to disk.

Example (in the VM, board running EdgeGuard built with mode=stream):
    sudo ~/colibry-flash-env/bin/python tools/capture_frames.py \
        --sdk ~/colibryNPU_SDK --out captures/session01 --count 200 --every 2

Each saved frame is 160x120 grayscale, exactly what the NNPA sees, so it can be
labelled and added to the training set directly.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

INPUT_START_MADDR_ADDR = 0x30000018   # NNPA input_start_maddr register
CAMIF_IMG_SIZE_CFG_ADDR = 0x2001E004  # CAMIF img_size_cfg register
NNPA_MEM_BASE = 0x30001000
MSG_NO_STREAMING = 0
MSG_READ_REGISTER = 3
MSG_WAIT_IMAGE_READY = 5
MSG_IMAGE_READY_FOR_DL = 10


def descramble_nnpa_image(raw: bytes, height: int, width: int) -> np.ndarray:
    """Reorder an NNPA-memory image (depth 1, packing level 3) into H x W.

    Same addressing as Colibry_spis_api.descramble_spi_img_nnpa, vectorised.
    """
    pack_lvl = 3
    h = np.arange(height)[:, None]
    w = np.arange(width)[None, :]
    row_addr_incr = (width + 1) // 2
    mem_row = h * row_addr_incr + w // 2
    mem_bank = (h + w) % 2
    mem_col = mem_bank * 8 + (mem_row & ((1 << pack_lvl) - 1)) * (8 >> pack_lvl)
    mem_row = mem_row >> pack_lvl
    idx = mem_row * 16 + mem_col
    buf = np.frombuffer(bytes(raw), dtype=np.uint8)
    return buf[idx].astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sdk", default=str(Path.home() / "colibryNPU_SDK"), help="ColibryNPU SDK root")
    ap.add_argument("--out", default="captures", help="output folder")
    ap.add_argument("--count", type=int, default=50, help="number of frames to save (0 = until Ctrl+C)")
    ap.add_argument("--every", type=int, default=1, help="save one frame out of N")
    ap.add_argument("--prefix", default="board", help="file name prefix")
    ap.add_argument("-p", default=None, help="FTDI URL, e.g. ftdi://ftdi:4232hp:5:2/2")
    ap.add_argument("--freq", type=float, default=10e6, help="SPI clock in Hz")
    args = ap.parse_args()

    sys.path.append(str(Path(args.sdk) / "riscv_runtime" / "tools"))
    try:
        from colibry_interfaces.colibry_spis_api import Colibry_spis_api
    except ImportError as exc:
        print(f"Cannot import the SDK SPIS API from {args.sdk}: {exc}")
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    intf = Colibry_spis_api(freq=args.freq, channel=2, p=args.p, api_test=False)

    print("Waiting for register access (is the firmware running?) ...")
    t0 = time.time()
    while intf.mmap_read(intf.SCU_CORE_MSG0_ADDR) != MSG_READ_REGISTER:
        intf.mmap_write(intf.SCU_CORE_MSG0_ADDR, MSG_READ_REGISTER)
        if time.time() - t0 > 10:
            print("Timeout: no answer from the firmware. Check it is running and the FTDI URL.")
            return 1

    size = intf.mmap_read(CAMIF_IMG_SIZE_CFG_ADDR)
    width, height = size & 0xFFFF, (size >> 16) & 0xFFFF
    addr = NNPA_MEM_BASE + intf.mmap_read(INPUT_START_MADDR_ADDR) * 16
    n_words = (width * height + 3) // 4
    print(f"Image {width}x{height}, NNPA input at 0x{addr:X}")
    if (width, height) != (160, 120):
        print("WARNING: expected 160x120 (QQVGA). Check camera_init() arguments.")

    saved = seen = 0
    intf.mmap_write(intf.SCU_CORE_MSG0_ADDR, MSG_WAIT_IMAGE_READY)
    try:
        while args.count == 0 or saved < args.count:
            if intf.mmap_read(intf.SCU_CORE_MSG0_ADDR) != MSG_IMAGE_READY_FOR_DL:
                time.sleep(0.002)
                continue
            raw = intf.mmap_readburst(addr, n_words, byte_array=True)
            intf.mmap_write(intf.SCU_CORE_MSG0_ADDR, MSG_WAIT_IMAGE_READY)
            seen += 1
            if (seen - 1) % args.every:
                continue
            img = descramble_nnpa_image(raw, height, width)
            name = out / f"{args.prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{saved:05d}.png"
            Image.fromarray(img, mode="L").save(name)
            saved += 1
            print(f"[{saved}] {name.name}  min={img.min()} max={img.max()} mean={img.mean():.1f}")
            if img.max() < 20:
                print("   very dark frame: check lens cap / exposure / lighting")
    except KeyboardInterrupt:
        pass
    finally:
        intf.mmap_write(intf.SCU_CORE_MSG0_ADDR, MSG_NO_STREAMING)
    print(f"Saved {saved} frames to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
