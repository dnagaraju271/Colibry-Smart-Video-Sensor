# EdgeGuard: low-power people counting on the Colibry NPU

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![Aidge 0.10](https://img.shields.io/badge/Aidge-0.10-0B6E99)](https://eclipse.dev/aidge/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<p align="center">
  <img src="docs/media/demo.gif" alt="EdgeGuard counting people crossing a line, live on the Colibry board" width="720">
</p>

<p align="center"><b><a href="https://github.com/dnagaraju271/Colibry-Smart-Video-Sensor/releases/tag/v1.0">▶ Watch the demo</a></b> (full video, release v1.0)</p>

*Built for the Aidge Challenge 2026 (ASYGN use case).*

EdgeGuard counts the people who cross a virtual line, entirely on the
**Colibry Tiny Evalboard**. The camera takes 160×120 grayscale frames, a 16k-parameter int8
person detector trained in Keras and quantized and exported with **Aidge** runs on the board's
NNPA, and the RISC-V core tracks each person and counts IN/OUT line crossings. Only the counts
leave the board, over Bluetooth Low Energy, to a small web dashboard: no image is ever stored or
sent. The whole board runs at 15 FPS on **2.2 mW**, measured on battery.

## Results

| Metric | Value |
|---|---|
| Frame rate on the board | **15 FPS** |
| Power, whole board, measured on battery | **2.2 mW** (0.59 mA at 3.7 V) |
| NNPA memory | **130 kB** of the 640 kB NNPA limit |
| Inference time on the board | **32.7 ms** |
| Detection F1, int8, held-out board images (IoU ≥ 0.5) | **0.81** ¹ |
| Parameters | **16,133** |

¹ Board-calibrated Aidge int8 model (same network and `.nnpa` size, int8 calibration on 128 board-camera
frames), on 93 held-out board test frames; see
[`LEGENDARY_TEST.md`](projects/edgeguard_firmware/docs/LEGENDARY_TEST.md). The model submitted to the
challenge scores 0.74 on the board validation frames.

The frame rate, inference time and power come from the board; the model figures are recomputed by
the deliverable notebook. Details: [deliverable/ISEP-ISEP-ASYGN/README.md](deliverable/ISEP-ISEP-ASYGN/README.md).

## System

```mermaid
flowchart LR
    CAM["Camera<br/>160×120 grayscale"] --> NNPA["NNPA<br/>int8 detector (Aidge)"]
    NNPA --> TRK["RISC-V<br/>tracker + IN/OUT line"]
    TRK --> BLE["Bluetooth LE<br/>counts only"]
    BLE --> WEB["Web dashboard"]
```

## Hardware

- **Board:** ASYGN Colibry Tiny Evalboard: ColibryNPU SoC (RISC-V core + NNPA neural accelerator,
  640 kB NNPA memory), PAG7920LT grayscale camera, nRF52 Bluetooth LE radio.
- **Power:** a single battery cell on the board's EXT_VBAT input; the S1 slider switches the
  whole board.
- **Host:** any computer with Bluetooth LE runs the receiver and the web dashboard.

<p align="center">
  <img src="docs/media/board.jpg" alt="The Colibry Tiny Evalboard mounted for a counting test" width="720">
</p>

## Aidge pipeline

1. **Keras training:** a compact grid detector (16,133 parameters) trained on 160×120 grayscale
   COCO people plus frames recorded with the board's own camera.
2. **Aidge PTQ int8:** the float32 model is loaded into Aidge and quantized post-training to int8,
   calibrated on representative images; F1 is checked float32 vs int8 with the Aidge CPU backend.
3. **`aidge_export_colibry`:** the quantized graph is exported to the `.nnpa` configuration the
   NNPA runs, together with the output quantization parameters the firmware needs.

The notebook [`EdgeGuard_Aidge.ipynb`](deliverable/ISEP-ISEP-ASYGN/EdgeGuard_Aidge.ipynb) runs
every step end to end. Our upstream Aidge contribution is described in
[`aidge_contribution.md`](projects/edgeguard_firmware/docs/aidge_contribution.md).

## Firmware

C firmware for the RISC-V core, on the ColibryNPU SDK
([`projects/edgeguard_firmware/`](projects/edgeguard_firmware/)):

- camera acquisition and NNPA inference at 15 FPS;
- output decoding, a background model that drops static false boxes, a multi-person tracker and
  IN/OUT line counting ([`edgeguard_postproc.c`](projects/edgeguard_firmware/edgeguard_postproc.c),
  [`eg_bg.c`](projects/edgeguard_firmware/eg_bg.c));
- a low-power loop: slow idle frame rate, fast wake-up when someone appears, sleep between frames;
- counts, heartbeat and battery voltage sent over Bluetooth LE;
- host unit tests (`make test`).

<p align="center">
  <img src="docs/media/live_detection.jpg" alt="Board camera frame with a detected person, the counting line and the IN/OUT counts at 15 FPS" width="560">
</p>

## Power measurement

The whole board, powered from its battery, draws **0.59 mA at 3.7 V = 2.2 mW** while counting at
15 FPS with continuous Bluetooth LE. Method and full breakdown:
[`docs/POWER.md`](projects/edgeguard_firmware/docs/POWER.md).

<p align="center">
  <img src="docs/media/power_measurement.jpg" alt="Current measurement of the whole board" width="48%">
  <img src="docs/media/battery_setup.jpg" alt="The board running on battery" width="48%">
</p>

## Bluetooth dashboard

The receiver ([`mac_receiver/edgeguard_ble_web.py`](projects/edgeguard_firmware/mac_receiver/edgeguard_ble_web.py))
listens to the board over Bluetooth LE and serves a local web page with the live IN/OUT counts,
link quality, board frame rate and battery voltage.

<p align="center">
  <img src="docs/media/ble_dashboard.png" alt="EdgeGuard Bluetooth web dashboard" width="720">
</p>

## How to reproduce

Everything needed to rerun the Aidge pipeline, rebuild and flash the firmware and start the
dashboard is in **[deliverable/ISEP-ISEP-ASYGN/README.md](deliverable/ISEP-ISEP-ASYGN/README.md)**.

## Repository layout

```
deliverable/ISEP-ISEP-ASYGN/   challenge deliverable: Aidge notebook, model, firmware, receiver
projects/edgeguard_firmware/   firmware sources, BLE receiver, tools, training, docs
docs/                          development notes and media (docs/media/)
scripts/                       dataset preparation and model scripts
configs/                       configuration files
tests/                         audits and test reports
```

## License

The code in this repository is released under the [MIT License](LICENSE). It does not cover the
ASYGN ColibryNPU SDK or `colibry-npu` tools (ASYGN's, under their own licence, not included), nor the
COCO images (their own Flickr licences; COCO annotations under CC BY 4.0).

## Author

**Dharavath Nagaraju**
[GitHub](https://github.com/dnagaraju271) · [LinkedIn](https://www.linkedin.com/in/dnagaraju)
