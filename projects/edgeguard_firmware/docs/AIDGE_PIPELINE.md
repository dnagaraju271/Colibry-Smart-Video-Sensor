# AIDGE pipeline: edgeguard_aidge_v1 (2026-12-16)

Phase 2 asks for the model to go through AIDGE. This page records what runs in
AIDGE, what does not and why, and the exact commands.

## Summary

| Stage | Tool | In AIDGE? |
|---|---|---|
| Dataset export | `tools/export_board_cam.py` | – |
| Float32 training | Keras, `training/train_edgeguard.py` | **No**: see "Why training is in Keras" |
| Keras → float ONNX | `tools/aidge/keras_to_onnx.py` | – (plain ONNX, checked in AIDGE) |
| ONNX import + float inference | `aidge_onnx.load_onnx`, `aidge_backend_cpu` | **Yes** |
| PTQ uint8 (calibration, clipping, scales, zero points) | `aidge_quantization.PTQ` | **Yes** |
| uint8 accuracy (simulation) | AIDGE fake-quantized graph, plus the QDQ ONNX in onnxruntime | **Yes** (AIDGE) + check |
| Export: QDQ ONNX | `tools/aidge/aidge_ptq.py` (AIDGE's scales written as QuantizeLinear/DequantizeLinear) | Scales from AIDGE, file written by our script |
| Compile to .nnpa | `nnpa-compiler` 0.2.1 (colibry-npu) | – (vendor compiler) |
| **Alternative:** PTQ int8 + .nnpa in one step | official `aidge_export_colibry` (AIDGE 0.10), `tools/aidge/export_colibry_official.py` | **Yes**: see "Official AIDGE export" |
| model_params | `tools/aidge/gen_model_params_aidge.py` | – |

Versions: aidge_core / backend_cpu / onnx / quantization / learning **0.11.2**
(PyPI, venv `~/venvs/aidge`, Python 3.12), onnxruntime 1.32.0 (checks only),
nnpa-compiler 0.2.1 (`uvx --from colibry-npu`), TensorFlow 2.18 / tf_keras
(`~/colibry-cnn-env`).

### Why training is in Keras (and not as in 30_bike_vision)
The official example `aidge_export_colibry/examples/30_bike_vision` does **not**
train in AIDGE either. It downloads a PyTorch-trained checkpoint
(`asygn/BikeDetectorQQVGA`, `bike_detector_fp32_qqvga.pt`, Hugging Face),
converts it with `aidge_interop_torch.wrap`, then runs `fuse_batchnorm`,
`quantize_network` int8 and `export` in AIDGE. Its model is Conv / depthwise Conv
+ BN + ReLU with a 1×1 Conv head of 5 channels (input x/127.5 − 1). Its loss is in
the unpublished PyTorch training. So the vendor flow is the same as ours: float
training outside AIDGE, everything after inside it.

`aidge_learning` 0.11.2 provides the losses BCE, CELoss, KD, MAE, MSE,
RobustCELoss and multiStepCELoss. The detector is trained with the v2 loss:
per-image positive BCE, top-64 hard negatives outside an ignore zone, GIoU and
Huber box terms (`train_edgeguard.detection_loss`). That cannot be written with
those losses without giving up the training that made v2 work. Float training
therefore stays in Keras. Everything after it (import, quantization, uint8
evaluation, export) uses AIDGE.

### Why the QDQ file is written by our script
With asymmetric uint8 (zero point), AIDGE's PTQ turns every ReLU into a Clip on
the quantized values. `aidge_quantization.set_to_qdq()` then stops with "Cannot
treat operator of type Clip", and AIDGE's CPU backend has no uint8 Clip kernel
for running the integer graph. `aidge_ptq.py` reads AIDGE's quantizer nodes
instead. Each computes `q = clip(x·mul + add, −128, 127)` (byte = q + 128).
Chaining them along the graph gives each tensor's absolute scale `1/M` and zero
point `a + 128`. Those values, AIDGE's int8 weight scales and int32 biases go
into a standard QDQ ONNX. Nothing is re-calibrated outside AIDGE.
nnpa-compiler 0.2.1 links layers by onnxruntime-style tensor names
(`*_QuantizeLinear_Output` / `*_DequantizeLinear_Output`) and needs
`dilations` on every Conv, so the export follows those conventions.

### Architecture and operators
Same as edgeguard_v2 (`training/edgeguard_model.py`): 160×120×1 → Conv 3×3 s2
(16) → depthwise 3×3 s2 → Conv 1×1 (32) → 8 × [depthwise 5×5 → Conv 1×1 → Add →
ReLU] → Conv 1×1 (5) = 30×40×5. 16,133 parameters. ONNX ops: Conv (group = 1
or C), Relu, Add, QuantizeLinear, DequantizeLinear, all on nnpa-compiler's
supported list. TensorFlow "same" padding with stride 2 (bottom/right only) is
written as explicit pads.

Quantization: uint8 activations with zero point, int8 weights **per-tensor**
(the NNPA has no per-channel scales), int32 biases, input scale 1/255 and zero
point 0 (the NNPA input byte is the camera pixel; compiler `-sfin 255`, as for v2).

## Commands

```bash
cd ~/Colibry-Smart-Video-Sensor/projects/edgeguard_firmware
W=~/edgeguard_data/aidge_work; mkdir -p $W

# 0. Environment (once)
~/.local/bin/uv venv --python 3.12 ~/venvs/aidge
~/.local/bin/uv pip install --python ~/venvs/aidge/bin/python \
    aidge_core aidge_backend_cpu aidge_onnx aidge_quantization aidge_learning onnxruntime

# 1. Dataset (step 3): 6 edge frames excluded, COCO merged, board frames x3
python3 tools/check_labels.py
python3 tools/export_board_cam.py --out ~/edgeguard_data/board_cam_v1 --base ~/edgeguard_data/processed --repeat 3

# 2. Float32 training (Keras), fine-tuned from v2
~/colibry-cnn-env/bin/python training/train_edgeguard.py --dataset ~/edgeguard_data/board_cam_v1 \
    --out ~/edgeguard_data/runs/aidge_v1_float --epochs 6 --lr 5e-4 --init models/edgeguard_v2.keras

# 3. Keras -> float ONNX (two venvs)
~/colibry-cnn-env/bin/python tools/aidge/keras_to_onnx.py dump \
    ~/edgeguard_data/runs/aidge_v1_float/best.weights.h5 $W/aidge_v1_weights.npz
~/venvs/aidge/bin/python tools/aidge/keras_to_onnx.py build $W/aidge_v1_weights.npz models/edgeguard_aidge_v1_float.onnx

# 4. AIDGE PTQ uint8 -> QDQ ONNX (+ .qparams.json); --check compares it with AIDGE's fake-quant graph
~/venvs/aidge/bin/python tools/aidge/aidge_ptq.py models/edgeguard_aidge_v1_float.onnx \
    models/edgeguard_aidge_v1_uint8_qdq.onnx --calib ~/edgeguard_data/board_cam_v1/images/train --n 64 --check 4

# 5. Accuracy: float (AIDGE), uint8 (AIDGE fake-quant and the QDQ file), v2 TFLite, same val set
for k in float:aidge_float:edgeguard_aidge_v1_float.onnx qdq:onnx:edgeguard_aidge_v1_uint8_qdq.onnx; do
  IFS=: read tag kind f <<< "$k"
  ~/venvs/aidge/bin/python tools/aidge/predict.py --kind $kind --model models/$f \
      --images ~/edgeguard_data/board_cam_v1/images/val --out $W/raw_aidge_v1_$tag.npz
done
~/venvs/aidge/bin/python tools/aidge/predict.py --kind aidge_fakequant --model models/edgeguard_aidge_v1_float.onnx \
    --calib ~/edgeguard_data/board_cam_v1/images/train --n 64 \
    --images ~/edgeguard_data/board_cam_v1/images/val --out $W/raw_aidge_v1_fakequant.npz
~/colibry-cnn-env/bin/python tools/aidge/eval_raw.py --dataset ~/edgeguard_data/board_cam_v1 \
    --raw aidge_v1_float=$W/raw_aidge_v1_float.npz aidge_v1_uint8_aidge=$W/raw_aidge_v1_fakequant.npz \
          aidge_v1_uint8_qdq=$W/raw_aidge_v1_qdq.npz \
    --tflite v2_uint8=models/edgeguard_v2_uint8.tflite --out models/edgeguard_aidge_v1_eval.json

# 6. Compile for the ColibryNPU
cd models && uvx --python 3.12 --from colibry-npu nnpa-compiler edgeguard_aidge_v1_uint8_qdq.onnx --verbose -sfin 255 \
    | tee edgeguard_aidge_v1_nnpa_compiler.txt && cd ..
#    -> models/edgeguard_aidge_v1_uint8_qdq.onnx.nnpa

# 7. model_params in a SEPARATE header (model_params.h stays on v2)
python3 tools/aidge/gen_model_params_aidge.py models/edgeguard_aidge_v1_uint8_qdq.qparams.json \
    --name edgeguard_aidge_v1_uint8 --layout HWC_PAD8 --out model_params_aidge_v1.h
```

## Official AIDGE export (aidge_export_colibry)

`https://gitlab.eclipse.org/eclipse/aidge/aidge_export_colibry`, commit 162a4c7.
It pins aidge_core/backend_cpu/onnx/quantization **0.10.0.post3**,
aidge_interop_torch 0.10.0 and colibry-npu **0.1.2**, so it has its own env:
`cd ~/venvs/aidge/aidge_export_colibry && uv sync --python 3.12` → `.venv`.
The 0.11.2 venv stays: the export's code uses the 0.10 API.

- `examples/10_hello_world`: OK. 528 bytes, 33 words, 1 buffer; 66 cycles; 0.1 µJ; "fits".
- edgeguard_aidge_v1 (`tools/aidge/export_colibry_official.py`, same steps as 30_bike_vision):

```
*** INFO: Parameter sfin=255, offin=0
*** INFO: Configuration scaling_din=2040, offset_din=257
*** INFO: The NNPA model configuration uses 18112 bytes, 1132 words, 2 buffers.
*** INFO: Inference requires 1269976 cycles
*** INFO: Power Consumption (rough estimation, VDD=0.8V): 68.7 uJ per inference
*** INFO: The NNPA model configuation + data fits the Colibry memory constraints
```
  (full log: `models/edgeguard_aidge_v1_official_export_log.txt`;
  .nnpa: `models/edgeguard_aidge_v1_official_int8.nnpa`, md5 fcb8750e…;
  output scale 0.13165055, zero point 128: `model_params_aidge_v1_official.h`)

Two changes were needed: remove the ONNX Identity node (the export has no
kernel for it), and run one forward pass before `fuse_to_metaop("@NNPA")` (its
memory manager needs the tensor dims). Calibration is batch 1, as in hello_world.

**Differences from our QDQ path:**
- The official export supports `dtype` "int8" and "float32" only. It uses
  symmetric int8 with zero point 128 on the NNPA, or 0 after a ReLU; there is no
  asymmetric uint8 (the head's zero point 181 in our export).
- Input: the model expects pixel/255, so the export sets the NNPA raw-input
  scaler to scaling_din 2040, offset_din 257. The camera byte p becomes about
  128 + p/2, i.e. **7 bits** of input. Our QDQ export keeps the identity scaler
  (4096/0, the full 8-bit pixel), the same as v2 on the board.

**Comparison on the same 560 val images.** colibry-npu has no bitstream
simulator, and its license forbids decoding a .nnpa, so each .nnpa is compared
through its own AIDGE integer reference. F1@0.5, all / board / COCO (false boxes
per board image):

| | All | Board | COCO |
|---|---|---|---|
| official int8 export (AIDGE 0.10 `quantize_network`) | 0.434 | 0.645 (0.51) | 0.380 |
| our uint8 QDQ (AIDGE 0.11 PTQ) | 0.422 | **0.672** (0.47) | 0.357 |
| float | 0.442 | 0.675 (0.46) | 0.380 |

Both .nnpa files have the same size, cycles and energy. **We keep the uint8
QDQ .nnpa** (`models/edgeguard_aidge_v1_uint8_qdq.onnx.nnpa`) for the board:
- It is better on the board frames (0.672 vs 0.645, fewer false boxes), the
  frames that matter for counting.
- It keeps the full 8-bit pixel input path that v2 already proved on the board.

The official .nnpa is kept as a second candidate. It can be checked on the board
the same way (below); then flash `model_params_aidge_v1_official.h`.

## On the board (only after "flash model")

```bash
# model at 0x20000 (sudo, ssh window)
sudo ~/colibry-flash-env/bin/python ~/colibryNPU_SDK/riscv_runtime/tools/bin_loader/colibry-flashtool.py \
    models/edgeguard_aidge_v1_uint8_qdq.onnx.nnpa 0x20000 -i spi
# calibration check: board output vs the AIDGE export (see README for capturing uart_calib.log)
make clean && make all board=EVBTINY mode=calibrate model_params=model_params_aidge_v1.h
~/venvs/aidge/bin/python tools/calibrate_ofmap_layout.py uart_calib.log models/edgeguard_aidge_v1_uint8_qdq.onnx
# official .nnpa instead: reference bytes for the saved frame from AIDGE 0.10, then compare
~/venvs/aidge/aidge_export_colibry/.venv/bin/python tools/aidge/export_colibry_official.py \
    models/edgeguard_aidge_v1_float.onnx --calib ~/edgeguard_data/board_cam_v1/images/train --n 64 \
    --out /tmp/official_export --frame calib_frame_160x120.png --frame-out official_ref.npy --frame-only
python tools/calibrate_ofmap_layout.py uart_calib.log official_ref.npy   # reads ./official_export_qparams.json
# lp5_fast with the new output quantization
make clean && make all board=EVBTINY lp=5 fast=1 model_params=model_params_aidge_v1.h
```
Restore v2: `backups/demo_safe_20261216/README.md`.

### Board state (2026-12-17, ~01:15)
Flashed with the board **powered** (by the user):

| Flash address | File | md5 |
|---|---|---|
| 0x20000 | `models/edgeguard_aidge_v1_uint8_qdq.onnx.nnpa` | f368ded8… |
| 0x0 | `bin/lp/edgeguard_lp5_fast_aidge_v1.bin` (lp=5, fast=1, `model_params_aidge_v1.h`, no UART) | d20ac515… |

Earlier boot of `edgeguard_lp5_fast_aidge_v1_uart.bin` (USB bench setup: J1 in, no battery):
- `CRC_TRACE_POST ... config_ok=1`, `Bitstream loading: OK`, model_size 1132 words
- `EG_SRAM 18 of 32 cuts on (code+data+stack 71944 bytes) lp=5`
- `Camera PAG7920LT detected`, `EG_BLE B seq=0`
- `model=edgeguard_aidge_v1_uint8`; idle 3 fps, wakes to 6 fps
- Two people boxed at 65–76 %; one crossing counted
- Board timing (`EG_LP`): readout 69.1 ms, **inference 32.3–33.9 ms** (export: 1,269,976 cycles = 31.7 ms at 40 MHz), post-processing 5.2–7.2 ms

Logs: `board_day_logs/aidge_v1_lp5_fast_uart_*20261217*` (local, not in git).

**Open (tomorrow):**
- **Calibration check** (`edgeguard_calib_aidge_v1.bin` + `calibrate_ofmap_layout.py`). It is the only check that proves the raw NNPA output matches AIDGE. The detections above can't tell AIDGE v1 from v2 at 0x20000: same size, output quantization 181/0.0925 vs 177/0.1029. The calibration build printed nothing on 12-16/17, probably because of the board's power state at the time (board off / J1 + battery), not the build. Not retried yet.
- Power measurements (`docs/POWER.md`, "AIDGE v1 builds").
- Walk test of lp5_fast with AIDGE v1.

Bench lessons from that night:
- The kernel tty (`cat /dev/ttyUSB2`) read 0 bytes while the board was printing; `tools/uart_log.py` (pyftdi) works.
- Flashing needs the board powered.
- With J1 in, S1 does not restart the chip: use PWR_OFF.

## Results (2026-12-16)

Training: 6 epochs, 17–27 min each on the 4-CPU VM (about 2 h), fine-tuned from v2.
val_loss 2.237 → 2.142. Dataset: board_cam_v1 (5,398 train / 560 val; val =
400 COCO + 160 board frames). PTQ: 64 calibration images. Output scale
0.0925248, zero point 181, input 1/255 / 0.

### 1. Accuracy (val, IoU ≥ 0.5, the training script's own decoder and matching)

F1 at the firmware threshold 0.5 (precision / recall, false boxes per image):

| Model | All 560 | Board 160 | COCO 400 |
|---|---|---|---|
| aidge_v1 float32 (AIDGE CPU) | **0.442** (0.431/0.453, 0.60) | **0.675** (0.529/0.932, 0.46) | 0.380 |
| aidge_v1 uint8, AIDGE PTQ simulation | 0.427 (0.404/0.453, 0.67) | 0.651 (0.500/0.932, 0.51) | 0.368 |
| aidge_v1 uint8, QDQ file for the compiler (onnxruntime) | 0.422 (0.397/0.450, 0.69) | **0.672** (0.522/0.943, 0.47) | 0.357 |
| edgeguard_v2 float32 | 0.395 | 0.489 | 0.362 |
| edgeguard_v2 uint8 (TFLite, now in flash) | 0.401 (0.370/0.437, 0.75) | 0.489 (0.341/0.864, 0.92) | 0.371 |

At 0.4 (lp5_fast's wake threshold), board: aidge_v1 uint8 0.581 against v2 uint8 0.422.
Float → uint8 costs 0.015–0.020 F1 on all frames and up to 0.024 on board frames.
On the board frames, aidge_v1 halves the false boxes of v2 and raises recall.
On COCO it is about the same as v2.
**Caveat:** the board val frames come from the same rooms and days as the
training frames. The 30 s chunk split with a 2 s guard keeps out near-duplicates,
not new scenes. The walk test on the board is the real check.

### 2. Memory (nnpa-compiler report, `models/edgeguard_aidge_v1_nnpa_compiler.txt`)
- Model configuration (weights + biases + layer setup): **18,112 bytes** (1,132 words of 16 bytes); 17,319 weights.
- Peak activations: **7,200 data words = 115,200 bytes**. The largest live pair is the 80×60×16 stem output plus its input.
- Total **133,312 bytes ≈ 130 kB ≤ 640 kB**. The compiler reports that it fits the Colibry memory constraints.

### 3. Cycles
**1,269,976 cycles** per inference, about 31.7 ms at 40 MHz. The board measured 32.2 ms for v2, the same structure.

### 4. Energy
**68.7 µJ per inference** (compiler estimate, VDD 0.8 V), the same as v2 because the
architecture and operator count are the same.

Files:
- `models/edgeguard_aidge_v1.keras`, `.weights.h5`: float, Keras
- `models/edgeguard_aidge_v1_float.onnx`: float ONNX that AIDGE imports
- `models/edgeguard_aidge_v1_uint8_qdq.onnx`, `.qparams.json`: AIDGE PTQ export
- `models/edgeguard_aidge_v1_uint8_qdq.onnx.nnpa`: for flash at 0x20000
- `models/edgeguard_aidge_v1_eval.json`, `_train_report.json`, `_train_history.csv`, `_nnpa_compiler.txt`
- `model_params_aidge_v1.h`: the layout HWC_PAD8 is assumed from v2, to be confirmed with calibrate_ofmap_layout.py
- `models/edgeguard_aidge_v1_official_int8.nnpa`, `.qparams.json`, `_official_export_log.txt`, `model_params_aidge_v1_official.h`: official aidge_export_colibry int8 export (not flashed)

## edgeguard_aidge_v2 (2026-12-17, not yet on the board)
- **Training:** aidge_v1 fine-tuned for 16 epochs (`training/train_edgeguard_v2.py`, lr 3e-4) with
  extra augmentation: dark/evening images, gamma, blur, sensor noise, ±8/6 px shift, 0.9–1.1 scale,
  horizontal flip. Same architecture, loss and board_cam_v1 split.
- **Best epoch:** 8, kept by board-val F1@0.5.
- **Pipeline:** `tools/aidge/run_v2_pipeline.sh` (train → ONNX → AIDGE PTQ → nnpa-compiler → official
  export → eval). `tools/aidge/after_v2_pipeline.sh` then builds the firmware.

Board val (bc_* images), F1@0.5, with false boxes per image:

| model | float | custom uint8 QDQ | official int8 |
|---|---|---|---|
| aidge_v1 | 0.675 (0.46) | 0.672 (0.47) | 0.645 (0.51) |
| aidge_v2 | 0.724 (0.33) | **0.726 (0.35)** | **0.736 (0.32)** |

All-val (COCO + board) is about the same: uint8 0.429 vs 0.422. Compiler: 18112 bytes, 1132 words,
1.27 M cycles, ≈ 68.7 µJ per inference (same as v1).

**Files:**
- `models/edgeguard_aidge_v2_uint8_qdq.onnx.nnpa` (685079be), `models/edgeguard_aidge_v2_official_int8.nnpa` (bcc426cf).
- `model_params_aidge_v2{,_official}.h`.
- `bin/lp/edgeguard_{lp5_fast,lp5_fast_uart,calib}_aidge_v2*.bin`.

The official build needs `input_rescale=1`; its output layout is unverified until the calibration check.
