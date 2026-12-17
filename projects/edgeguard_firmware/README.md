# EdgeGuard firmware: person detection, tracking and counting on ColibryNPU

Complete Phase 2 pipeline for the Colibry Tiny Evalboard (PAG7920LT camera, nRF52832 BLE):

```
PAG7920LT 160x120 @4 fps -> CAMIF -> ISP -> NNPA (grid detector, 40x30x5)
  -> RISC-V: confidence filter -> NMS -> tracking (IDs) -> virtual-line count
  -> UART log + USER LED blink per crossing + BLE beacon (in / out / visible)
```

The camera → NNPA → BLE sequence follows the SDK example `40_video_numbers_ble`, the
vendor's working camera path. Differences from the old `camera_live_test` that explain
the FIFO overflow and ISP scaler error:

| | old `camera_live_test` | EdgeGuard |
|---|---|---|
| Frame rate | 150 fps | **4 fps** (vendor value) |
| ISP | scaler programmed by hand 160x120 → 40x30 | **no manual ISP setup**; model input is 160x120, like the vendor flow |
| Order | ISP regs, then camera | NNPA bitstream → buffers → `camera_init()` → wait for frame-start IRQ |

## What has been verified (without the board)

- `edgeguard_postproc.c`: 11 unit tests (detection decoding, NMS, tracking, both
  crossing directions, two people at once, jitter rejection, fast walker, missed
  frames) pass, also under AddressSanitizer/UBSan. `make test`
- On 200 synthetic frames the C decoder gives the same boxes as
  `decode_predictions()` in the training script (within 2 px; 199/200 identical counts).
- `main.c` compiles and **links against your SDK** (from `~/Colibry-Mac-Build`) in all
  three modes with a RISC-V GCC: 59 KB of 128 KB SRAM in run mode.
- Tools tested with TensorFlow 2.18.1 (same as your VM) on a model from your
  `build_model()`: export → `model_params.h` → simulated board log → calibration picks
  the correct layout (HWC / CHW / padded).

**Not yet verified: anything on the physical board.** Steps 1–6 below are that check.

## Files

| File | Purpose |
|---|---|
| `main.c` | Firmware: camera, NNPA, post-processing, LED, BLE, PC streaming handshake |
| `edgeguard_postproc.c/.h` | Decode + NMS + tracker + line counter (pure C, host-testable) |
| `app_config.h` | All settings: FPS, thresholds, line position, BLE |
| `model_params.h` | Output quantization; **generated** by `tools/gen_model_params.py` |
| `tools/capture_frames.py` | Save camera frames as PNG (vendor handshake: the board waits for each frame) |
| `tools/live_web.py` | Live viewer, walk test, dataset recorder (fast non-blocking preview) |
| `tools/spis_fast.py` | Non-blocking preview protocol + big SPI transfers (checked against the SDK read) |
| `tools/fps_bench.py` | Board fps / cut-frame / preview-speed sweep over camera frame rates |
| `tools/walk_report.py` | Walk-test scoring and tracker replay (reads the board fps from the log) |
| `tools/export_detector_int8.py` | Keras → uint8 TFLite (+ `nnpa-compiler`) |
| `tools/gen_model_params.py` | TFLite → `model_params.h` |
| `tools/calibrate_ofmap_layout.py` | Proves board inference = PC inference; finds output layout |
| `tools/ble_receiver.py` | Shows counts received over Bluetooth (run on the Mac) |
| `test/test_postproc.c` | Unit tests |
| `eg_bg.c/.h` | Background model + gate, illumination changes (pure C, host-testable) |
| `tools/eg_bg.py` | Integer-exact Python copy of `eg_bg.c` (replay) |
| `tools/bg_replay.py` | Background-gate replay on recorded walk sessions; `--uart` summarises a board run |
| `tools/gen_bg_golden.py`, `test/test_bg.c`, `test/bg_golden.h` | C == Python golden test (`make test`, or on the board: `mode=bgtest`) |
| `models/edgeguard_v2*` | Trained detector: .keras, uint8 .tflite, compiled .nnpa |
| `training/` | `train_edgeguard.py` (trainer) and `edgeguard_model.py` (architecture) |
| `own_labels/` | Review sheets + verified boxes for 39 of your 111 images |

## Board day (one script)

`board_day.sh` runs every board step in order, asking before each one:
check → **back up flash** → write model → camera frames → dataset capture → NNPA-vs-PC proof
→ live counting. Run it inside the VM, in a terminal you can type into:

```bash
ssh -t nagaraju@192.168.64.3      # from the Mac
bash ~/Colibry-Smart-Video-Sensor/projects/edgeguard_firmware/board_day.sh
```
Before that: connect the board, then in UTM's toolbar USB menu give the FTDI device to the VM.
The binaries it loads are built by `vm_build.sh` (from the Mac, no board needed).

## Setup (VM `colibry-x86-vm`)

```bash
cp -r /path/to/shared/edgeguard_firmware ~/Colibry-Smart-Video-Sensor/projects/
cd ~/Colibry-Smart-Video-Sensor/projects/edgeguard_firmware
make test                                  # host tests, no board needed
pip install tf_keras==2.18.*               # in the CNN venv (was missing)
```

If `make all` fails with `lis2dw12.c: No such file`, edit
`~/colibryNPU_SDK/components_drivers/BOARDS/colibry_board.mk` line 3 to `lis2dw12.cpp`
(the Mac SDK copy has only the `.cpp`).

UART log capture used below (`/dev/ttyUSB2`, 115200):
```bash
stty -F /dev/ttyUSB2 115200 raw -echo -ixon -ixoff cs8 -cstopb -parenb
cat /dev/ttyUSB2 | tee uart.log
```
**2026-12-17:** in the VM this kernel-tty capture read 0 bytes while the board
was printing. Use `python tools/uart_log.py run <session> --seconds N` (pyftdi,
`~/colibry-flash-env/bin/python`); it writes `<session>/uart.jsonl`. It holds the
probe: stop it before flashing. Flashing also needs the board **powered** (the
flash chip is on the board's supply); a flash with the board off has no effect.

## Step 1–2: camera frames on the PC (the current blocker)

The NNPA input size comes from the model in flash, so a 160x120-input model must be
in flash first. **Back up flash sector 0x20000 before overwriting it**
(`scripts/board/read_flash_sector_jtag_cache_safe.py`).

`models/edgeguard_v2_uint8.tflite.nnpa` is the trained detector (see "Trained model" below),
compiled with nnpa-compiler 0.2.1 with per-tensor quantization: 18,112 bytes, 1,269,976 cycles
(about 32 ms at 40 MHz), about 69 µJ per inference by the compiler's estimate.
`model_params.h` already matches it.

```bash
make nnpa bitstream=models/edgeguard_v2_uint8.tflite.nnpa
make clean && make all board=EVBTINY mode=stream
make tosram                                         # run from SRAM
sudo ~/colibry-flash-env/bin/python tools/capture_frames.py \
     --sdk ~/colibryNPU_SDK --out captures/test --count 20
```
Pass condition: PNGs show the real scene (not black). The script prints min/max/mean.
If frames are still dark, change `EG_VIDEO_FPS` to 2 and check lighting/lens.

Then **collect your dataset with the board camera** (the mission book recommends
this because it closes the gap between training images and the real camera):
people walking past at the final test location, empty scenes, 1–4 people,
different lighting. Aim for 300+ frames (`--count 300 --every 2`). Label boxes with
CVAT or LabelImg (YOLO format) and add them to the training set.

## Quantization: per-tensor only

`nnpa-compiler` 0.2.1 warns *"per-channel quantization which is not supported by the
hardware"* for TensorFlow's default int8 export, so the board output can silently differ
from the PC. `tools/export_detector_int8.py` therefore forces per-tensor quantization
(`_experimental_disable_per_channel = True`). Re-export any older `.tflite` (including the
own-count CNN) this way before trusting board results.

## Trained model (edgeguard_v2)

Data: 4,400 COCO images rebuilt at 160x120 grayscale on the VM (`build_coco_160x120.py`:
3,000 with 1–6 people of at least 24 px, 1,000 empty, 400 for validation) plus 32 of your
own images with verified boxes. Architecture: 16 k parameters, 8 residual blocks with 5x5
depthwise convolutions (receptive field about 135 px), output 40x30x5 like before.

Fixes over phase 5: ignore zone around each person (phase 5 trained the cells next to
people as hard negatives), small people ignored rather than negative, zoom-out / mosaic /
flip / brightness augmentation, 60 epochs + 25 fine-tuning (phase 5: 5 epochs).

| | phase 5 (balanced) | v1 (COCO) | v2 (+ own images) |
|---|---|---|---|
| F1, COCO-style validation | 0.069 (160x128 val set) | 0.37 | 0.36 |
| False boxes per image | 35–48 | 0.5 | 0.7 |
| Held-out own scenes 007/009/013/014: exact count | – | 31 % | **46 %** |
| Held-out own scenes: within ±1 | – | 69 % | **85 %** |
| int8 vs float | – | same F1 (0.37–0.39) | – |

Firmware-level counting (int8 model → the exact C code in `edgeguard_postproc.c`, threshold
0.5, nested-box filter `EG_CONTAIN_PCT` 70): held-out scenes 46 % exact, 82 % within ±1,
mean error 0.74 people (101 counted vs 104 true); all 111 own images 44 % / 90 % / 0.68
(250 vs 260). The nested-box filter removes a second, smaller box inside a person, which
plain NMS keeps because the IoU stays under 0.5.

`test/sim_sequence.c` runs the firmware post-processing over a sequence of model outputs
(tracking + line counting) for PC-side replay of captured frames.

The validation sets differ (phase 5 used 300 images at 160x128), so compare the phase-5
column as an order of magnitude only. Per-frame counts are noisy; the firmware counts
line crossings with tracking, which tolerates single missed frames.

Retrain / fine-tune (VM, `colibry-cnn-env` with tf_keras):
```bash
python training/train_edgeguard.py --dataset ~/edgeguard_data/processed --own <N_person folders> --out runs/v3 --epochs 25 --lr 5e-4 --init models/edgeguard_v2.keras
```
Biggest next gain: label board-camera frames (step 2) and fine-tune on them.

## Step 3: model on the board, inference verified

```bash
# retrain on board images (train_colibry_person_detector.py, 160x120), then:
python tools/export_detector_int8.py --model runs/<run>/model.keras \
       --images captures datasets/mobile_160x120 --out models/edgeguard_detector_uint8.tflite --compile
python tools/gen_model_params.py models/edgeguard_detector_uint8.tflite
make nnpa bitstream=models/edgeguard_detector_uint8.tflite.nnpa
make clean && make all board=EVBTINY mode=calibrate && make tosram   # capture UART to uart_calib.log
python tools/calibrate_ofmap_layout.py uart_calib.log models/edgeguard_detector_uint8.tflite
python tools/gen_model_params.py models/edgeguard_detector_uint8.tflite --layout <BEST>
```
Pass condition: `MATCH: board inference agrees with TFLite`. This is the end-to-end
proof the audit said was missing.

## Step 4: tracking and counting (UART + USER LED)

```bash
make clean && make all board=EVBTINY && make tosram
```
UART prints per frame: `F 12 dets=2 visible=2 in=3 out=1 total=4` plus boxes, and
`CROSSING` lines. The USER LED blinks on each counted crossing.
Pass condition: walk past N times in each direction and compare with the counter.
Tune in `app_config.h`: `EG_LINE_ORIENT/EG_LINE_POS_PX` (where people walk),
`EG_SCORE_THRESHOLD` (raise if false boxes, lower if missed people).

### Frame rate and frame health

`EG_VIDEO_FPS` is the boot frame rate; the PC can change it at run time
(`EG_CMD_SET_FPS` in `SCU_CORE_MSG_1`; `live_web.py --fps N`). Tracker settings
that are durations (`EG_STATIC_MS`, `EG_MAX_MISSED_MS`, `EG_SIDE_CONFIRM_MS`) are
converted to frames at the current rate. CAMIF/ISP clocks are gated only during
inference; the board deep-sleeps only before the next exposure starts. A frame
whose readout may have overlapped the gating (exposure pin), or that raised an
NNPA input-loader overflow / ISP size error, is skipped (`EG_SKIP`, tracker sees
an empty frame). Every 10 frames:
`EG_FRAME n received (camif img_count=..) fps=.. cam_missed=.. skipped=.. ovf=.. sizeerr=.. late=.. mean=.. top=.. mid=.. bot=..`
(cumulative counters; `top/mid/bot` = mean of 10-row bands, a cut frame has a dark bottom band).

```bash
sudo ~/colibry-flash-env/bin/python tools/fps_bench.py            # live_web.py stopped
```
sweeps 2, 4, 5, 6, 8 fps: board fps with the preview off and on, skipped/late
frames, brightness, preview speed; results in `bench_runs/<time>/`.

### Background gate and lighting (`eg_bg.c`)

The camera frame is reduced to 40x30 cell means (4x4 pixels, the NNPA output grid);
a background of the empty scene (2.4 KB, 8.8 fixed point) is learned
`EG_BG_BOOT_MS` (5 s) after boot, once auto-exposure has settled, averaging
`EG_BG_LEARN_MS` of frames, and again on demand: **"Calibrate background"** in
`live_web.py` (`EG_CMD_CALIB_BG`). The room must be empty while it learns.

- **Gate.** After NMS, a box is dropped when fewer than `EG_BG_FG_PCT` (20 %) of
  its cells differ from the background by more than `EG_BG_FG_LEVEL` (16) grey
  levels. Brightness is fitted per box first (gain 1/2..2 and offset), so exposure
  and lamp changes don't make the background look new, and each cell may match the
  background up to one cell (4 px) away, so camera shake doesn't either.
- **Illumination.** When more than `EG_BG_LIGHT_PCT` (60 %) of the cells change
  by more than `EG_BG_CHANGE_LEVEL` while the frame keeps the scene's structure
  (whole-frame correlation >= `EG_BG_LIGHT_NCC`), the background is re-learned and
  tracking is suspended for `EG_BG_HOLD_MS` (1.5 s, no new tracks, no counts).
  Cells of people tracked just before keep their old background, re-lit with the
  global gain/offset, so a seated person is not absorbed by a lamp switch.
- **Slow update** (time constant `EG_BG_TAU_MS`, 8 s) only outside active tracks
  and kept boxes (+1 cell), so a person standing still is not absorbed.
- **Diagnostics.** `EG_BG <frame> st=ok ev=- chg=3 g=99 mean=130/129 kept=1 drop=1
  [100,28,113,57 fg=0 D] [20,30,60,110 fg=85 K]` for every frame with boxes or an
  event (else every 10 frames); `fg` = % of differing cells, `D`/`K` = dropped /
  kept, `fg=255` = not tested (learning or held). `EG_BG_CFG` at boot. The 'F' line
  and its box lines list only the kept boxes, so `walk_report.py` replays what the
  tracker saw. The viewer draws dropped boxes red and dashed.

Offline replay on the 2026-12-04 sessions (`tools/bg_replay.py`, snapshot frames
only, about one per 6 board frames; background learned from the first 3 snapshots):

| | 143400 | 150007 | 142307 (camera knocked twice) |
|---|---|---|---|
| Short boxes (< 45 px: wall object, window glare) dropped | 256/256 (0-2 %) | 64/64 (0-2 %) | 139/145 |
| People (boxes >= 50 px tall) kept | 107/107 | 11/11 | 143/152 |
| Synthetic lamp on/off every 8 snapshots: events detected | 37/37 | 8/8 | - |

The 9 people lost in 142307 were in view when the camera was knocked: the
illumination rule re-learned the whole frame (the knock kept most of the
structure) and they stay part of the background until they move. A person who
arrives during the 1.5 s hold after a lamp switch is learned in the same way.
Tracker replay of 143400 with the snapshot decisions (`--track`): false boxes in
the empty phases 171 -> 10 and 124 -> 7, counts unchanged (3 in / 3 out).

```bash
python3 tools/bg_replay.py walk_sessions/20261204_143400 --sheet /tmp/s.png   # kept green, dropped red
python3 tools/bg_replay.py walk_sessions/20261204_143400 --lamp 8              # synthetic lamp
python3 tools/bg_replay.py walk_sessions/<new session> --uart                  # what the board decided
python3 tools/gen_bg_golden.py && make test                                     # C == Python (host cc)
make clean && make all board=EVBTINY mode=bgtest                                # same test on the board CPU
```

**Board test 2026-12-07** (`walk_sessions/20261207_board_A`, logged headless with
`tools/uart_log.py`; commands over SPIS with `tools/uart_log.py cmd` / `tools/eg_cmd.py`):

- Empty room after boot and after a reboot: 0 visible, 0 counts (827 frames).
- `EG_CMD_CALIB_BG` over SPIS: taken, `EG_BG_CALIB`, learned 1 s later.
- Ceiling light on/off x2 (final firmware): 4 `light` events, each on the first
  frame of the change, 0 counts. Lamp alone: no change in the image.
- Standing still ~55 s: box kept at fg 63-90 % the whole time, not absorbed
  (the tracker's static rule still hides it from `visible` after 5 s).
- Found and fixed on the board: (1) a walker close to the camera (60-90 % of
  the frame) was taken for a light change and the old hold dropped all boxes:
  the light test now uses only the cells outside people, and a hold only blocks
  new tracks; (2) `fg_pct` 20 dropped walkers half out of the frame or in front
  of a static false box (5-19 %): now 8 (static boxes 0-4 % in 2020 samples);
  walk 4 (11 passes) replays 1/1 -> 6/3; (3) the saturated frame when the light
  comes back (NCC 28-47) missed the light test: `EG_BG_LIGHT_ALL_PCT`; (4) a
  kept false box protected its own background: only tracks that move or have
  moved (`EG_BG_MOVED_PX`) are protected. C == Python after each change
  (`EG_BGTEST PASSED`, 16 golden frames).
- Deep-sleep hang (twice, both with a big scene change): the PLL-off sleep
  waited for an exposure edge that never came. Now the sleep is skipped while
  the exposure pin is high and an RTC tick (`EG_SLEEP_WAKE_MS`, nRF 32 kHz clock
  kept on) ends it after ~2 frame periods (`EG_DIAG sleep backstop`,
  `wake_to=` on `EG_FRAME`); no hang since, `wake_to=0`.
- Not the gate: with the camera as it is now (people in the top half of the
  image) the right side is detected late, so right-to-left walkers often get
  fewer than `side_confirm` frames on their start side, and walk 5 counted 0/2
  (2/2 walked); a replay without the gate counts no more. Tracker/view issue,
  to look at separately.

## Step 5: BLE

On the Mac: `pip install bleak && python tools/ble_receiver.py`
Pass condition: `IN=.. OUT=.. TOTAL=..` updates on the Mac when someone crosses.
The vendor nRF52832 app (`40_video_numbers_ble/NRF52832_APP`) must be on the nRF;
it is the one the kit ships with. Use `--raw` if nothing is decoded.

## Step 6: power / energy per inference

```bash
make toflash        # firmware boots alone from flash (Probe must be unplugged)
```
PPK2 in Source Meter mode, 2 V on EXT_VBAT/GND (J2), Probe disconnected. On the
trace, identify the NNPA inference window (between frame received and LED/UART
activity); energy = mean power × duration. Compare with the compiler's estimate. For
lower power: `EG_PRINT_DETECTIONS 0`, fewer BLE heartbeats, lower FPS.

## BLE payload (8 bytes, little-endian)
`0xAC 0x54 | seq | in (u16) | out (u16) | visible (u8)`

## Phase 2 report and results

- `report/EdgeGuard_Phase2_Report.pdf`: AIDGE Challenge Phase 2 report (2 December 2026).
- `results/`: training and evaluation reports (JSON), training histories, counting results per frame
  and per threshold (CSV, from the firmware's C code), the nnpa-compiler report, and a replay of the
  firmware post-processing on our scene 005.

## Low power (stage C)

`make all board=EVBTINY lp=5` builds the low-power firmware. `lp=1..4` are
the intermediate steps, and `tools/build_lp.sh` builds them all into
`bin/lp/`. Steps, current estimates and the PPK2 procedure are in
[docs/POWER.md](docs/POWER.md). The Mac BLE receiver (`mac_receiver/`) needs
`--heartbeat 30` with lp=5.
