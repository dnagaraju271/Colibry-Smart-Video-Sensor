#!/usr/bin/env python3
"""Verify on-board inference and find the NNPA output memory layout.

1. Build and run the firmware with `make all board=EVBTINY mode=calibrate`,
   capturing UART to a log (see README). The firmware grabs one camera frame,
   runs the NNPA, and dumps the raw NNPA input and output memory.
2. Run:
     python tools/calibrate_ofmap_layout.py uart_calib.log models/edgeguard_detector_uint8.tflite

The script rebuilds the exact camera frame the NNPA saw, runs the same frame
through the TFLite model on the PC, and compares the board output with the PC
output for every supported memory layout. A match proves end-to-end inference
on the board is correct (roadmap step 3); the best layout name goes into
model_params.h via `gen_model_params.py --layout <NAME>`.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_frames import descramble_nnpa_image  # noqa: E402

GRID_H, GRID_W, CH = 30, 40, 5


def parse_block(text: str, tag: str) -> bytes:
    m = re.search(rf"{tag}_BEGIN (\d+)\s*\n(.*?)\n{tag}_END", text, re.S)
    if not m:
        raise SystemExit(f"{tag} block not found in log. Was the firmware built with mode=calibrate?")
    n = int(m.group(1))
    hexdata = re.sub(r"[^0-9a-fA-F]", "", m.group(2))
    data = bytes.fromhex(hexdata[: 2 * n])
    if len(data) != n:
        print(f"WARNING: {tag} has {len(data)} bytes, expected {n} (UART loss?)")
    return data


def layout_views(raw: np.ndarray):
    need = {"HWC": GRID_H * GRID_W * CH, "CHW": GRID_H * GRID_W * CH,
            "HWC_PAD8": GRID_H * GRID_W * 8, "HWC_PAD16": GRID_H * GRID_W * 16}
    out = {}
    if len(raw) >= need["HWC"]:
        out["HWC"] = raw[: need["HWC"]].reshape(GRID_H, GRID_W, CH)
        out["CHW"] = raw[: need["CHW"]].reshape(CH, GRID_H, GRID_W).transpose(1, 2, 0)
    if len(raw) >= need["HWC_PAD8"]:
        out["HWC_PAD8"] = raw[: need["HWC_PAD8"]].reshape(GRID_H, GRID_W, 8)[..., :CH]
    if len(raw) >= need["HWC_PAD16"]:
        out["HWC_PAD16"] = raw[: need["HWC_PAD16"]].reshape(GRID_H, GRID_W, 16)[..., :CH]
    return out


def run_tflite(model: Path, img: np.ndarray) -> np.ndarray:
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
    except ImportError:
        import tensorflow as tf  # type: ignore
        Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_path=str(model))
    interp.allocate_tensors()
    i, o = interp.get_input_details()[0], interp.get_output_details()[0]
    x = img[None, :, :, None]
    if i["dtype"] == np.uint8:
        x = x.astype(np.uint8)
    else:  # int8 or float model
        scale, zp = i["quantization"]
        f = x.astype(np.float32) / 255.0
        x = np.clip(np.round(f / scale + zp), -128, 127).astype(i["dtype"]) if scale else f
    interp.set_tensor(i["index"], x)
    interp.invoke()
    return interp.get_tensor(o["index"])[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("tflite", type=Path)
    ap.add_argument("--save-frame", type=Path, default=Path("calib_frame.png"))
    args = ap.parse_args()

    text = args.log.read_text(errors="replace")
    inp = parse_block(text, "EG_INPUT")
    ofm = np.frombuffer(parse_block(text, "EG_OFMAP"), dtype=np.uint8)

    img = descramble_nnpa_image(inp, 120, 160)
    try:
        from PIL import Image
        Image.fromarray(img, mode="L").resize((640, 480)).save(args.save_frame)
        print(f"Camera frame seen by NNPA -> {args.save_frame} "
              f"(min={img.min()} max={img.max()} mean={img.mean():.1f})")
    except Exception as exc:  # pragma: no cover
        print(f"(could not save frame: {exc})")
    if img.max() < 20:
        print("WARNING: frame is almost black. Fix the camera first (lighting, exposure, FPS).")

    ref = run_tflite(args.tflite, img).astype(np.int16)
    if ref.shape != (GRID_H, GRID_W, CH):
        print(f"ERROR: TFLite output shape {ref.shape}, expected {(GRID_H, GRID_W, CH)}")
        return 1

    print("\nLayout       exact   within±2   mean|diff|")
    best, best_score = None, -1.0
    for name, view in layout_views(ofm).items():
        diff = np.abs(view.astype(np.int16) - ref)
        exact, near = float((diff == 0).mean()), float((diff <= 2).mean())
        print(f"{name:<11} {exact:7.1%}   {near:7.1%}   {diff.mean():8.2f}")
        if near > best_score:
            best, best_score = name, near

    print()
    if best_score >= 0.95:
        print(f"MATCH: board inference agrees with TFLite using layout {best}.")
        print(f"Next: python tools/gen_model_params.py {args.tflite} --layout {best}")
        return 0
    print("No layout matches well. Possible causes:")
    print("  - the .nnpa in flash is not compiled from this .tflite (re-run make nnpa bitstream=...)")
    print("  - the output uses a different NNPA memory packing: send the log + .tflite for analysis")
    first = ref.reshape(-1)[:16]
    print("  reference first 16 values (HWC):", " ".join(f"{v:02x}" for v in first))
    print("  board dump first 32 bytes      :", " ".join(f"{v:02x}" for v in ofm[:32]))
    return 2


if __name__ == "__main__":
    sys.exit(main())
