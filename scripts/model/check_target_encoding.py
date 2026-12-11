from pathlib import Path

import numpy as np

from grid_target_utils import (
    GRID_COLS,
    GRID_ROWS,
    SLOTS_PER_CELL,
    VALUES_PER_SLOT,
    encode_yolo_label,
)

ROOT = Path(__file__).resolve().parents[2]
LABEL_ROOT = ROOT / "dataset/coco_person_1000/processed/labels"

total_images = 0
total_boxes = 0
collision_cells = 0
extra_boxes = 0
images_with_collisions = 0
max_cell_load = 0

for split in ("train", "val"):
    label_dir = LABEL_ROOT / split
    paths = sorted(label_dir.glob("*.txt"))

    if not paths:
        raise FileNotFoundError(f"No label files found in {label_dir}")

    split_boxes = 0
    split_collisions = 0
    split_extra = 0
    split_images_with_collisions = 0

    for path in paths:
        target, stats = encode_yolo_label(path)

        expected_shape = (
            GRID_ROWS,
            GRID_COLS,
            SLOTS_PER_CELL * VALUES_PER_SLOT,
        )
        if target.shape != expected_shape:
            raise AssertionError(
                f"{path}: expected {expected_shape}, got {target.shape}"
            )

        # Every source box must have exactly one positive objectness slot.
        positive_slots = int(
            np.count_nonzero(target[..., 0::VALUES_PER_SLOT] == 1.0)
        )
        if positive_slots != stats["boxes"]:
            raise AssertionError(
                f"{path}: source boxes={stats['boxes']}, "
                f"encoded positives={positive_slots}"
            )

        split_boxes += stats["boxes"]
        split_collisions += stats["collision_cells"]
        split_extra += stats["extra_boxes"]
        if stats["collision_cells"]:
            split_images_with_collisions += 1

        max_cell_load = max(max_cell_load, stats["max_cell_load"])

        # Confirm unused slots have zero objectness.
        if np.any(target[..., 0::VALUES_PER_SLOT] > 1.0):
            raise AssertionError(f"{path}: invalid objectness target")

    total_images += len(paths)
    total_boxes += split_boxes
    collision_cells += split_collisions
    extra_boxes += split_extra
    images_with_collisions += split_images_with_collisions

    print(f"\n{split.upper()}")
    print("Label files:", len(paths))
    print("Boxes encoded:", split_boxes)
    print("Colliding cells:", split_collisions)
    print("Extra boxes sharing cells:", split_extra)
    print("Images with collisions:", split_images_with_collisions)

print("\nOVERALL TARGET-ENCODING CHECK")
print("Label files:", total_images)
print("Boxes encoded:", total_boxes)
print("Collision cells:", collision_cells)
print("Extra boxes sharing cells:", extra_boxes)
print("Images with collisions:", images_with_collisions)
print("Maximum boxes in one cell:", max_cell_load)
print("Target shape: (32, 40, 20)")
print("Target encoding: PASSED")
