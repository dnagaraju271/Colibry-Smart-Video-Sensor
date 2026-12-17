# Draft issues for eclipse/aidge (2026-12-17, not posted)

Two drafts for `https://gitlab.eclipse.org/eclipse/aidge/aidge_export_colibry`.
The first is about `aidge_learning`, so it may belong in the aidge_learning
project instead. Review before posting; nothing here has been sent.

Environment used for both:
- Ubuntu 24.04 VM (x86_64, 4 CPUs), Python 3.12.
- AIDGE from PyPI: `aidge_core`, `aidge_backend_cpu`, `aidge_onnx`, `aidge_quantization`, `aidge_learning` **0.11.2**.
- `aidge_export_colibry` **0.1.0** at commit **162a4c7** (2026-10-23), in its own `uv sync` env, which pins `aidge_core` / `aidge_quantization` **0.10.0.post3** and `colibry-npu` **0.1.2**.
- Target: Colibry EvalboardTiny with the PAG7920LT camera (160×120, 8-bit grayscale).

---

## Issue A: No detection loss in aidge_learning, so object detectors can't be trained (or fine-tuned) in AIDGE

**Summary**

We'd like to train a small single-class object detector end to end in AIDGE,
then quantize and export it with aidge_export_colibry. `aidge_learning` 0.11.2
provides classification and regression losses only, so the detector has to be
trained in another framework and imported.

**What we found**

```python
import aidge_learning
print([n for n in dir(aidge_learning.loss) if not n.startswith("_")])
# ['BCE', 'CELoss', 'KD', 'MAE', 'MSE', 'RobustCELoss', 'multiStepCELoss']
```

The example `examples/30_bike_vision` does not train in AIDGE either. It
downloads a PyTorch checkpoint (`asygn/BikeDetectorQQVGA`,
`bike_detector_fp32_qqvga.pt`), wraps it with `aidge_interop_torch.wrap`, then
runs `fuse_batchnorm`, `quantize_network` and `export`.

**Our use case**

The detector is a grid head (160×120×1 input → 30×40×5 output: objectness + 4 box
values per cell, about 16 k parameters). It's trained with:
- per-image positive BCE on objectness, with top-k hard negatives outside an
  ignore zone around each person;
- GIoU + Huber on the box values, for positive cells only.

This needs per-sample masking, top-k selection and a box IoU term, which can't
be expressed with the losses above. A BCE/MSE-only fine-tune trains a different
objective, so we keep training in Keras and use AIDGE from ONNX import onward.

**Request**

One of:
1. A documented way to define a custom loss in Python, with autograd through
   `aidge_learning`, e.g. composing existing tensor ops; or
2. A reference detection loss (anchor-free / grid-based objectness + box
   regression, e.g. as used for the bike detector); or
3. If detector training is out of scope, a note in the export README that
   detectors are expected to be trained outside AIDGE (as in 30_bike_vision).

**Minimal repro:** the `dir(aidge_learning.loss)` call above. There's no error to
reproduce; it's a missing feature.

---

## Issue B: aidge_export_colibry is int8-only, and the camera input becomes 7 bits

**Summary**

`aidge_export_colibry.export()` accepts `dtype` "int8" or "float32" only
(`export.py` lines 71–74). With a model whose input is `pixel / 255`, the
compiler configures the NNPA raw-input scaler so that the camera byte p becomes
about `128 + p/2`. That's 7 bits of effective input precision, where the sensor
gives 8. Also:
- nothing in the generated runtime (or in the Colibry SDK) writes the
  `INPUT_DATA_RESCALE` register;
- the scaling only appears in the bitstream's read-only `RD_INPUT_SCALING` /
  `RD_INPUT_OFFSET`.

So an application that feeds the NNPA from the camera has to apply it itself.

**Steps to reproduce**

1. Any float ONNX model with a 1×1×120×160 input in [0, 1] (ours: a small
   Conv/depthwise-Conv detector, 16 k parameters).
2. Follow `examples/30_bike_vision`: `load_onnx` → `quantize_network(...,
   int8)` with calibration tensors in [0, 1] → forward pass →
   `fuse_to_metaop("@NNPA")` → `export(..., dtype="int8")`.
3. The compiler log shows:
   ```
   *** INFO: Parameter sfin=255, offin=0
   *** INFO: Configuration scaling_din=2040, offset_din=257
   ```
   i.e. (p + 257) × 2040 / 4096 ≈ 128 + 0.498·p.
4. Compiling an equivalent asymmetric **uint8** QDQ ONNX of the same model
   directly with `nnpa-compiler -sfin 255` (colibry-npu 0.2.1 or 0.1.2) gives
   `scaling_din=4096, offset_din=0` (identity, all 8 bits).

**Measured effect** (our validation set, F1 at IoU ≥ 0.5, threshold 0.5):

| | Board-camera frames (160) | All (560) |
|---|---|---|
| float | 0.675 | 0.442 |
| AIDGE 0.11 PTQ, uint8 + zero point, QDQ → nnpa-compiler | 0.672 | 0.422 |
| aidge_export_colibry int8 (AIDGE 0.10 `quantize_network`) | 0.645 | 0.434 |

On the camera frames, the int8 path loses about 3 points that the uint8 path
keeps. Both .nnpa files have the same size and cycle count (18,112 bytes,
1,269,976 cycles).

**Questions / requests**

1. Could the export support an unsigned 8-bit input, so a uint8 camera byte maps
   1:1 into the first layer, as the compiler already allows for QDQ models?
   An option to keep asymmetric uint8 activations (zero point ≠ 128) would also
   help.
2. If the 7-bit input is intended, could the generated runtime (or the SDK's
   camera path) copy `RD_INPUT_SCALING` / `RD_INPUT_OFFSET` into
   `INPUT_DATA_RESCALE`, or could the README say that the application must?
   The generated `main.cpp` feeds pre-quantized int8 + 128 bytes from the CPU,
   so the camera case isn't covered.
3. Minor, from the same run:
   - an ONNX `Identity` node has no exportable backend (we removed it before import);
   - `fuse_to_metaop("@NNPA")` failed in the memory manager until one forward
     pass had run on the graph (tensor dims unset).

**Minimal repro script:** `tools/aidge/export_colibry_official.py` in our
repository (about 170 lines; it follows 30_bike_vision). We can attach a float
ONNX that shows it (70 kB) if that helps.
