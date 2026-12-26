# Aidge contribution: 2 issues + 1 merge request (ready to submit, not posted)

Prepared 2026-12-20 from `docs/aidge_gitlab_issues_draft.md` and what we learned in the
ASYGN challenge. Nothing here has been posted. Submit from your own GitLab account
(gitlab.eclipse.org needs an Eclipse account).

- Issue 1 → `https://gitlab.eclipse.org/eclipse/aidge/aidge_learning/-/issues/new`
- Issue 2 → `https://gitlab.eclipse.org/eclipse/aidge/aidge_export_colibry/-/issues/new`
- Merge request → `aidge_export_colibry`, patch `docs/aidge_mr/0001-docs-examples-fix-links-to-30_bike_vision-add-tips-f.patch`

---

## Issue 1 (aidge_learning)

**Title:** No way to train a grid object detector in aidge_learning (no detection loss, no documented custom loss)

**Body:**

```markdown
### Summary
We trained a small single-class person detector for the Colibry NPU and wanted to train it in Aidge,
then quantize and export it with `aidge_export_colibry`. `aidge_learning` 0.11.2 has classification and
regression losses only, so the detector has to be trained in another framework and imported.

### Environment
- Ubuntu 24.04 (x86_64), Python 3.12
- aidge_core / aidge_backend_cpu / aidge_onnx / aidge_quantization / aidge_learning 0.11.2 (PyPI)

### What we found
    import aidge_learning
    print([n for n in dir(aidge_learning.loss) if not n.startswith("_")])
    # ['BCE', 'CELoss', 'KD', 'MAE', 'MSE', 'RobustCELoss', 'multiStepCELoss']

The detection example of `aidge_export_colibry` (`examples/30_bike_vision`) does not train in Aidge either:
it loads a PyTorch checkpoint (`asygn/BikeDetectorQQVGA`) through `aidge_interop_torch.wrap`.

### Our use case
Grid detector, 160×120×1 input → 30×40×5 output (objectness + 4 box values per cell), 16 k parameters,
Conv / depthwise Conv / ReLU / Add only. Its loss:
- objectness: per-image BCE with top-k hard negatives, ignoring the cells around each person;
- boxes: GIoU + Huber, on positive cells only.

This needs per-sample masking, a top-k selection and a box-IoU term, which the losses above cannot
express. Training with BCE/MSE only would optimise a different objective, so we train in Keras and use
Aidge from the ONNX import onward (import, PTQ, int8 evaluation, export).

### Request (any one of)
1. A documented way to write a custom loss in Python with autograd through `aidge_learning`
   (composing existing tensor operators).
2. A reference detection loss for grid / anchor-free detectors (objectness + box regression), e.g. the
   one used for the bike detector.
3. If detector training is out of scope: a note in the docs that detectors are expected to be trained
   outside Aidge and imported (as in `30_bike_vision`).

There is no error to reproduce: the `dir()` call above shows the missing feature.
```

---

## Issue 2 (aidge_export_colibry)

**Title:** Input range: a [0, 1] model gets a 7-bit NNPA input, and the camera path must apply INPUT_DATA_RESCALE itself (undocumented)

**Body:**

```markdown
### Summary
`export(..., dtype="int8")` quantizes the input to int8. The bike example normalises the input to
[-1, 1] (`image / 127.5 - 1`), which gives `p - 128` for a camera byte `p`: all 8 bits. This
requirement is only a code comment in `30_bike_vision` ("Aidge quantization assumes that the input is
always normalized between [-1, 1]"); it is not in the README.

A model trained on `p / 255` ([0, 1]) still exports without any warning, but the compiler then sets
the NNPA raw-input scaler to `scaling_din=2040, offset_din=257`, i.e. about `128 + p/2`: **7 bits** of
the pixel reach the first layer.

Second point: nothing in the generated runtime writes the NNPA `INPUT_DATA_RESCALE` register; the
scaling is only in the bitstream (`RD_INPUT_SCALING` / `RD_INPUT_OFFSET`). The generated `main.cpp`
writes already-quantized input data from the CPU, so this is fine there, but an application whose
camera interface writes frames straight into the NNPA input must copy the scaling itself.

### Environment
- aidge_export_colibry 0.1.0 at commit 162a4c7 (`uv sync`: aidge_core / aidge_quantization
  0.10.0.post3, colibry-npu 0.1.2), Python 3.12, Ubuntu 24.04
- Target: Colibry EvalboardTiny, PAG7920LT camera (160×120, 8-bit grayscale)

### Steps to reproduce
1. A float ONNX model with a 1×1×120×160 input in [0, 1].
2. As in `examples/30_bike_vision`: `load_onnx` → `quantize_network(..., int8)` with calibration
   tensors in [0, 1] → one forward pass → `fuse_to_metaop("@NNPA")` → `export(..., dtype="int8")`.
3. The export log shows:
       *** INFO: Parameter sfin=255, offin=0
       *** INFO: Configuration scaling_din=2040, offset_din=257
   i.e. (p + 257) × 2040 / 4096 ≈ 128 + 0.498·p.

### Effect we measured
On our board-camera frames (F1 at IoU ≥ 0.5) the effect depends on the model: for one model the int8
export with this 7-bit input scored 0.645 against 0.672 for an 8-bit-input uint8 QDQ compile of the same
model (same .nnpa size and cycles); for a later fine-tuned model it made no measurable difference. So
the impact is model-dependent, but it is silent.

### Requests
1. Document the input range in the README (and/or warn at export time when the calibrated input range
   is [0, 1] instead of [-1, 1]).
2. Document that an application feeding the NNPA from the camera must apply the model's input scaling
   (`RD_INPUT_SCALING` / `RD_INPUT_OFFSET` → `INPUT_DATA_RESCALE`), or let the generated runtime do it.
3. Optionally: an unsigned 8-bit input mode, so a uint8 camera byte maps 1:1 into the first layer
   (the compiler already supports it for uint8 QDQ models with `-sfin 255`).

### Smaller points from the same work
- An ONNX `Identity` node has no Colibry export kernel; we remove it before import.
- `fuse_to_metaop("@NNPA")` fails in the memory manager unless one forward pass has run first.

A merge request with README tips for these points follows (examples/README.md).
```

---

## Merge request (aidge_export_colibry)

**Branch:** `docs/examples-readme-links-input-range` (from commit 162a4c7)

**Title:** docs(examples): fix links to 30_bike_vision, add tips for exporting your own model

**Description:**

```markdown
Documentation only, `examples/README.md`:

- The README links to `./30_bike_detector`, but the example folder is `30_bike_vision`: the links were
  broken. Renamed in the table, the heading and the text.
- New section "Exporting your own model: tips", from exporting our own detector (ASYGN challenge):
  - normalise the input to [-1, 1]; with a [0, 1] model the NNPA input scaler uses only 7 bits of the
    camera pixel (`scaling_din=2040, offset_din=257`);
  - when the camera interface feeds the NNPA, the application applies the bitstream's input scaling;
  - run one forward pass before `fuse_to_metaop(graph, "@NNPA")`;
  - remove ONNX `Identity` nodes before import;
  - copy outputs with `np.array` (not `np.asarray`) when running several forward passes.

No code change. Related issue: "Input range: a [0, 1] model gets a 7-bit NNPA input ...".
```

**How to submit:**
```bash
git clone https://gitlab.eclipse.org/<your-user>/aidge_export_colibry.git   # your fork
cd aidge_export_colibry
git checkout -b docs/examples-readme-links-input-range 162a4c7   # or rebase onto current main
git am /path/to/0001-docs-examples-fix-links-to-30_bike_vision-add-tips-f.patch
git push -u origin docs/examples-readme-links-input-range
# then open the merge request on gitlab.eclipse.org against eclipse/aidge/aidge_export_colibry
```
Eclipse projects require the Eclipse Contributor Agreement (ECA) signed for the account's e-mail, and
a `Signed-off-by` line: add it with `git commit --amend -s` before pushing.
