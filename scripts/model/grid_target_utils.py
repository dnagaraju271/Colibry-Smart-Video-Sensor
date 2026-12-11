from pathlib import Path

import numpy as np

GRID_ROWS = 32
GRID_COLS = 40
SLOTS_PER_CELL = 4
VALUES_PER_SLOT = 5


def encode_yolo_label(label_path):
    """
    Encode class-0 YOLO labels into a (32, 40, 20) target tensor.

    Each slot stores:
        [objectness, cell_relative_x, cell_relative_y, width, height]

    x/y are relative to the grid cell. Width/height are normalized
    to the full image. Objectness is 1 for occupied slots, otherwise 0.

    Boxes in the same cell are assigned deterministically from largest
    area to smallest area. More than four boxes in a cell is an error.
    """
    label_path = Path(label_path)
    cells = {}
    total_boxes = 0

    content = label_path.read_text().strip()

    for line_number, line in enumerate(content.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"{label_path}:{line_number}: expected 5 values, got {len(parts)}"
            )

        try:
            cls, cx, cy, width, height = map(float, parts)
        except ValueError as exc:
            raise ValueError(
                f"{label_path}:{line_number}: non-numeric label"
            ) from exc

        values = np.asarray([cls, cx, cy, width, height], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{label_path}:{line_number}: non-finite value")

        if cls != 0:
            raise ValueError(
                f"{label_path}:{line_number}: expected person class 0, got {cls}"
            )

        if not (
            0.0 <= cx <= 1.0
            and 0.0 <= cy <= 1.0
            and 0.0 < width <= 1.0
            and 0.0 < height <= 1.0
        ):
            raise ValueError(
                f"{label_path}:{line_number}: box values outside valid range"
            )

        col = min(int(cx * GRID_COLS), GRID_COLS - 1)
        row = min(int(cy * GRID_ROWS), GRID_ROWS - 1)

        cells.setdefault((row, col), []).append(
            (cx, cy, width, height)
        )
        total_boxes += 1

    target = np.zeros(
        (GRID_ROWS, GRID_COLS, SLOTS_PER_CELL * VALUES_PER_SLOT),
        dtype=np.float32,
    )

    collision_cells = 0
    extra_boxes = 0
    max_cell_load = 0

    for (row, col), boxes in cells.items():
        if len(boxes) > SLOTS_PER_CELL:
            raise ValueError(
                f"{label_path}: cell (row={row}, col={col}) has "
                f"{len(boxes)} boxes, but capacity is {SLOTS_PER_CELL}"
            )

        max_cell_load = max(max_cell_load, len(boxes))

        if len(boxes) > 1:
            collision_cells += 1
            extra_boxes += len(boxes) - 1

        # Give slots a deterministic order: larger objects first.
        boxes.sort(key=lambda box: (-(box[2] * box[3]), box[1], box[0]))

        for slot, (cx, cy, width, height) in enumerate(boxes):
            offset_x = cx * GRID_COLS - col
            offset_y = cy * GRID_ROWS - row
            start = slot * VALUES_PER_SLOT

            target[row, col, start:start + VALUES_PER_SLOT] = (
                1.0,
                offset_x,
                offset_y,
                width,
                height,
            )

    return target, {
        "boxes": total_boxes,
        "collision_cells": collision_cells,
        "extra_boxes": extra_boxes,
        "max_cell_load": max_cell_load,
    }
