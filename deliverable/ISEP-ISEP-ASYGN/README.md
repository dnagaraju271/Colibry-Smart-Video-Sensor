# EdgeGuard: person counter on the ColibryNPU (ASYGN Aidge challenge, ISEP-ISEP-ASYGN)

EdgeGuard counts the people who cross a virtual line in front of a **Colibry Tiny Evalboard**.

1. The camera takes 160×120 grayscale frames.
2. A small int8 detector, quantized and exported with **Aidge**, runs on the NNPA.
3. The RISC-V tracks the people and counts each line crossing.
4. The in/out counts go to a Mac over **Bluetooth Low Energy**.

## Results

| | |
|---|---|
| Detection F1 (int8, board validation frames, IoU ≥ 0.5, threshold 0.5) | **0.74** (float32: 0.72) |
| Frame rate | **15 FPS** |
| Inference time on the board | **32.7 ms** (compiler estimate: 1,269,976 cycles = 31.7 ms at 40 MHz) |
| Board power, whole board, BLE-only build | **0.59 mA at 3.7 V = 2.2 mW** |
| Parameters | 16,133 (15,552 weights + 581 biases) |
| Weight memory | float32 63.0 kB (64,532 B); int8 17.5 kB (17,876 B: int8 weights + int32 biases) |
| NNPA configuration (.nnpa) | 17.7 kB (18,112 B = 1,132 words of 16 B) |
| Peak activations | 112.5 kB (115,200 B = 7,200 words of 16 B) |
| NNPA memory in total | 130.2 kB of 640 kB |
| Energy per inference (NNPA only, compiler estimate, VDD 0.8 V) | 68.7 µJ |

1 kB = 1024 B. The notebook recomputes every model figure in this table (step 8). The frame rate,
inference time and power come from the board.

## Contents

```
ISEP-ISEP-ASYGN/
├── EdgeGuard_Aidge.ipynb     the notebook: Keras model -> Aidge -> PTQ int8 -> F1 -> .nnpa -> figures
├── requirements.txt          exact Python packages of the tested environment (pip freeze)
├── data/
│   ├── board_val/            160 board-camera validation frames + YOLO labels (class cx cy w h)
│   └── calib/                the 64 images the int8 quantization was calibrated with
├── model/
│   └── edgeguard_aidge_v2.keras   the trained float32 detector
├── firmware/                 C sources for the ColibryNPU RISC-V (ColibryNPU SDK)
│   ├── main.c                acquisition, NNPA inference, BLE, low-power loop
│   ├── edgeguard_postproc.[ch]   decoding, tracker, line counting
│   ├── eg_bg.[ch]            background model that drops static false boxes
│   ├── app_config.h          all settings
│   ├── model_params.h        output quantization of the shipped .nnpa (+ its md5)
│   ├── Makefile              make final / make all / make check_model / make test
│   ├── test/                 host unit tests (make test)
│   └── bin/
│       ├── edgeguard_lp5_cont_f15_idle15_aidge_v2_official.bin   firmware, flash at 0x0
│       └── edgeguard_aidge_v2_official_int8.nnpa                 model,    flash at 0x20000
└── mac_receiver/
    ├── edgeguard_ble_web.py  BLE receiver + local web page
    └── index.html
```

The full training set (5,398 images: COCO people at 160×120 grayscale, plus frames recorded with the board's
camera) is not included. The notebook needs only the two subsets in `data/` (see *Data and licences*).

## 1. Run the notebook

**Requirements:**
- Linux or macOS with Python **3.12** (tested: 3.12.3 on Linux x86_64). `aidge_export_colibry` supports 3.10–3.12.
- About 3 GB of disk for the packages, which include TensorFlow.
- Internet access for the installation. Most packages come from PyPI, but **`aidge_export_colibry` installs from
  git at `https://gitlab.eclipse.org/eclipse/aidge/aidge_export_colibry` (commit `162a4c7`), so
  gitlab.eclipse.org must be reachable** (no account needed). Behind a firewall that blocks it, clone that
  repository elsewhere and install it with `pip install ./aidge_export_colibry`.
- No GPU and no board needed.

`requirements.txt` is the `pip freeze` of the environment the notebook was tested in, so every version is
pinned. The main ones:

| Package | Version |
|---|---|
| Python | 3.12 |
| aidge-core, aidge-backend-cpu, aidge-onnx, aidge-quantization | 0.10.0.post3 |
| aidge_export_colibry | commit `162a4c7` |
| colibry-npu (NNPA compiler) | 0.1.2 |
| tensorflow / tf-keras | 2.18.1 / 2.18.0 |
| numpy / onnx | 1.26.4 / 1.17.0 |
| pillow / h5py / matplotlib | 13.0.0 / 3.16.0 / 3.11.2 |
| jupyter / nbconvert / ipykernel | 1.1.1 / 7.18.0 / 7.4.0 |
| bleak (for `mac_receiver/`) | 3.1.0 |

```bash
cd ISEP-ISEP-ASYGN
python3.12 -m venv .venv            # or: uv venv --python 3.12 .venv
source .venv/bin/activate
pip install -r requirements.txt     # or: uv pip install -r requirements.txt
jupyter notebook EdgeGuard_Aidge.ipynb        # then Run > Run All Cells
# or without a browser:
jupyter nbconvert --to notebook --execute --inplace EdgeGuard_Aidge.ipynb
```

The notebook must run from this folder, because it reads `data/`, `model/` and `firmware/bin/`. It runs top to
bottom in about 3–4 minutes on a laptop CPU. It writes everything to `outputs/`:

- `edgeguard_aidge_v2_float.onnx`: the Keras model converted to ONNX;
- `colibry_export/dnn/aidge_model_bitstream.nnpa`: the exported model. The notebook checks that it is
  byte-identical to `firmware/bin/edgeguard_aidge_v2_official_int8.nnpa` (md5 `bcc426cf…`), and that
  `firmware/model_params.h` holds this model's output scale and md5;
- `export_log.txt`: the Colibry compiler's report;
- `model_summary.json`: all the figures of step 8.

**The steps:**

| # | Step | Tool |
|---|---|---|
| 1 | Load the 160 board validation frames and the 64 calibration images | numpy, Pillow |
| 2 | Load the trained float32 Keras detector (16,133 parameters) | tf_keras |
| 3 | Write it as ONNX, operator by operator (Conv, depthwise Conv, ReLU, Add only) | onnx |
| 4 | Import into Aidge, compile for CPU, check against Keras (max difference ~1e-5) | `aidge_onnx`, `aidge_backend_cpu` |
| 5 | Post-training quantization: int8 weights and activations, int32 biases | `aidge_quantization.quantize_network` |
| 6 | F1 on the board validation set, float32 vs int8 | Aidge CPU backend |
| 7 | Export to the ColibryNPU bitstream | `aidge_export_colibry.export(dtype="int8")` |
| 8 | Weight memory (float32 / int8), parameters, peak activations, cycles, energy | compiler report + graph |

**Why training is not in the notebook.** The detector was trained in Keras with these losses:
- per-image binary cross-entropy with hard negatives outside an ignore zone around each person;
- GIoU and Huber terms for the boxes.

Aidge 0.10 has no such loss. The official `aidge_export_colibry` example (`30_bike_vision`) also starts from a
model trained outside Aidge. Everything after training runs in Aidge: import, quantization, int8 evaluation and
export.

## 2. Build and flash the firmware

The prebuilt files in `firmware/bin/` are what runs on the board. To rebuild the firmware you need:
- the **ColibryNPU SDK** at `~/colibryNPU_SDK`, or set `COLIBRY_SDK_PATH`;
- the RISC-V toolchain `riscv32-corev-elf-gcc` (CORE-V GCC 14.1, as shipped for the SDK).

The final build is the BLE-only build **`lp5_cont_f15_idle15_aidge_v2_official`**:
- low-power step 5 (the CPU sleeps between frames; UART off);
- continuous BLE advertising with live updates (`ble=cont`);
- 15 FPS both idle and active;
- the official Aidge int8 model with its input scaling (`input_rescale=1`, the default).

```bash
cd firmware
make final     # = make clean; make all board=EVBTINY lp=5 fast=1 input_rescale=1 ble=cont idle_fps=15 active_fps=15
               #   then copies build/edgeguard_flash_copy.bin to bin/edgeguard_lp5_cont_f15_idle15_aidge_v2_official.bin
make test      # optional: host unit tests of the post-processing and background model (no board, no SDK)
```

`make final` gives a byte-identical copy of the prebuilt `.bin` (md5 `afbd8569…`).

**Model parameters match the .nnpa.** `firmware/model_params.h` is the default and belongs to the shipped
model: output scale 0.135583282, zero point 128, and `EG_MODEL_NNPA_MD5` = md5 of
`bin/edgeguard_aidge_v2_official_int8.nnpa`. Two checks keep them together:
- every `make all` (also a plain `make all`) compares that md5 with the `.nnpa` before compiling and stops with
  `check_model: FAILED` if they differ (`make check_model` runs the check alone; `NNPA=path` checks another file);
- the notebook (steps 5 and 7) checks the header's scale against Aidge's quantization and its md5 against the
  exported `.nnpa`.

A new model needs a new `model_params.h` (scale from step 5, md5 from step 7).

**Flash.** The ColibryProbe must be on USB and the board powered (J1 in, PWR_OFF toggled on). Stop every other
program that uses the probe's FTDI first (serial console, live viewer). Flash the model and then the firmware,
with the SDK's flash tool over SPI. The tool needs `pyftdi`, `pyserial`, `pyusb` and `numpy`. On Linux, run it
with `sudo` or add a udev rule for the FTDI.

```bash
FLASH=$COLIBRY_SDK_PATH/riscv_runtime/tools/bin_loader/colibry-flashtool.py
# 1) model (.nnpa) at 0x20000
python3 $FLASH firmware/bin/edgeguard_aidge_v2_official_int8.nnpa 0x20000 -i spi
# 2) firmware at 0x0
python3 $FLASH firmware/bin/edgeguard_lp5_cont_f15_idle15_aidge_v2_official.bin 0x0 -i spi
```

Then press PWR_OFF twice (off, then on) to restart the board. The camera faces the passage, and the counting line
is the vertical middle of the image (x = 80 px, ±8 px dead band). A person moving to the left of the image counts
as **in**, to the right as **out** (`EG_COUNT_INVERT` in `app_config.h` swaps them).

## 3. BLE receiver (Mac)

The board's nRF52832 advertises as `ColibryNPU`. The receiver connects to it and subscribes to the vendor
characteristic `3cee0101-b206-de4e-78f1-4cf912a7ce51`. Each notification carries 8 bytes:
`0x54AC | seq | in (2) | out (2) | visible`. The firmware sends one every second and at once on each count
change. It also sends the battery voltage every 30 s (`0x54AD`).

```bash
cd mac_receiver
python3 -m pip install bleak==3.1.0     # version tested (see requirements.txt)
python3 edgeguard_ble_web.py --demo     # page test without Bluetooth (fake counts), Ctrl+C to stop
python3 edgeguard_ble_web.py            # real board
open http://127.0.0.1:8080
```

On the first real run, macOS asks to allow Bluetooth for the terminal (System Settings > Privacy & Security >
Bluetooth). Then start the receiver again.

The page shows the in/out counts, people in view, link state, battery voltage and a power panel:
type the measured current and voltage and it shows P = V × I.

Options:
- `--mode scan`: adverts only, no connection;
- `--host 0.0.0.0`: open the page from a phone;
- `--log FILE`: CSV of the counts;
- `--vbat-log FILE`: CSV of the battery voltage.

## 4. Power measurement

The measurement covers the **whole board** (ColibryNPU, camera, nRF52832 BLE chip, regulators). The board runs
from a 3.7 V LiPo with the probe unplugged, so no current flows in or out through the probe's signal lines.

```
 LiPo +  ──►  ammeter (or PPK2 in Ampere Meter mode)  ──►  J6 +   (EXT_VBAT)
 LiPo −  ─────────────────────────────────────────────────►  J6 −   (GND)
```

1. Flash the model and the firmware as in section 2. Then power off and **unplug the ColibryProbe**.
2. **Remove jumper J1**, leave the coin-cell holder BT1 empty, and put slider S1 on EXT_VBAT.
3. Put the meter in series with the battery's + lead to **J6 +**. J6 is a JST ZH 1.5 mm connector:
   **check the polarity** on the board first.
4. Wait about 15 s: the background model learns the empty scene (~6 s).
5. Average the current over at least 60 s. With a PPK2, use Source Meter at 3.7 V on J6 instead of the
   battery, and nRF Connect Power Profiler at 100 kS/s.

The receiver page shows the counts, so you can check the board is working during the measurement.

Result: **0.59 mA at 3.7 V = 2.2 mW**, for the board running at 15 FPS with continuous BLE.
The NNPA itself uses about 68.7 µJ per inference (compiler estimate).

*Alternative with the probe connected:* replace jumper J1 with the meter, wired from the probe's 3.3 V side to
the board's EXT_VBAT side. The board then runs at 3.3 V, and the probe's UART and SPI lines can feed or draw a
little current that bypasses J1. Use it for a quick check.

## Data and licences

- **Board-camera images (ours).** The 644 labelled board images (421 with a person, 223 without) were recorded
  by our team with the Colibry Tiny Evalboard camera and labelled by us. This folder contains 180 of them: the
  160 frames in `data/board_val/` (names `bc_*`) and 20 of the calibration images in `data/calib/` (`bc_*`).
- **COCO images.** 44 of the 64 calibration images in `data/calib/` (names = COCO image ids, e.g.
  `000000011631.png`) come from the [COCO dataset](https://cocodataset.org/), resized to 160×120 grayscale.
  The COCO annotations are licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the images remain under their own Flickr licences
  (see the [COCO terms of use](https://cocodataset.org/#termsofuse)). They are included only to reproduce the
  int8 calibration.
- **Software.** `aidge_export_colibry` and the Aidge packages are Eclipse Aidge projects (EPL-2.0).
  `colibry-npu` and the ColibryNPU SDK are ASYGN's, under their own licence. The SDK is not included.
