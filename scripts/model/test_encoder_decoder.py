from pathlib import Path
import tempfile

import numpy as np

from grid_target_utils import encode_yolo_label
from evaluate_dense_detector import decode_and_nms

ROOT = Path(__file__).resolve().parents[2]

def make_output(target):
    """Build artificial logits that exactly represent encoded targets."""
    out = np.full(target.shape, -10.0, dtype=np.float32)

    for row, col in np.argwhere(target[..., 0::5].any(axis=-1)):
        for slot in range(4):
            offset = slot * 5
            if target[row, col, offset] != 1:
                continue

            out[row, col, offset] = 10.0

            for j in range(1, 5):
                value = float(target[row, col, offset + j])
                value = np.clip(value, 1e-6, 1 - 1e-6)
                out[row, col, offset + j] = np.log(
                    value / (1 - value)
                )

    return out


# Test a known person box.
label_text = "0 0.5125 0.515625 0.2 0.3\n"

with tempfile.TemporaryDirectory() as temp:
    label_path = Path(temp) / "known_box.txt"
    label_path.write_text(label_text)

    target, stats = encode_yolo_label(label_path)
    predictions = make_output(target)
    boxes, scores = decode_and_nms(predictions)

    expected = np.array(
        [0.5125 - 0.2/2, 0.515625 - 0.3/2,
         0.5125 + 0.2/2, 0.515625 + 0.3/2]
    )

    print("Known-box test")
    print("Encoded boxes:", stats["boxes"])
    print("Expected box:", expected)
    print("Decoded boxes:", boxes)
    print("Scores:", scores)

    assert len(boxes) == 1, (
        f"Expected one box, but decoder returned {len(boxes)}"
    )
    assert np.allclose(boxes[0], expected, atol=1e-5), (
        "Decoded box does not match the known box"
    )

    # Test an empty image.
    empty_path = Path(temp) / "empty.txt"
    empty_path.write_text("")

    empty_target, empty_stats = encode_yolo_label(empty_path)
    empty_predictions = make_output(empty_target)
    empty_boxes, empty_scores = decode_and_nms(empty_predictions)

    print("\nEmpty-image test")
    print("Encoded boxes:", empty_stats["boxes"])
    print("Decoded detections:", len(empty_boxes))

    assert len(empty_boxes) == 0, (
        "Expected zero detections for an empty target"
    )

print("\nPASS: encoder-decoder round-trip tests")
