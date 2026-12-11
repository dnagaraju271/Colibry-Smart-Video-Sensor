#!/usr/bin/env python3
"""One-command wider-model experiment for Colibry Smart Video Sensor.

Uses the existing expanded COCO training split and the same 300-image
validation split. It trains a wider separable-convolution detector, evaluates
it, runs a confidence sweep and score diagnostics, creates a visualization,
and compares results against prior models. Existing runs are never overwritten.

Place this file in scripts/model/ and run:
    python scripts/model/run_wider_person_detector_pipeline.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "scripts/model"
DATASET_DIR = ROOT / "dataset/coco_person_hardneg/processed"
RUN_NAME = "fresh_coco_wide_expanded_training"
RUN_DIR = ROOT / "runs" / RUN_NAME

GENERATED = {
    "model": MODEL_DIR / "_auto_wide_model.py",
    "train": MODEL_DIR / "_auto_train_wide_expanded.py",
    "evaluate": MODEL_DIR / "_auto_eval_wide_expanded.py",
    "sweep": MODEL_DIR / "_auto_sweep_wide_expanded.py",
    "diagnose": MODEL_DIR / "_auto_diag_wide_expanded.py",
    "visualize": MODEL_DIR / "_auto_visualize_wide_expanded.py",
}


def log(message: str) -> None:
    print(f"\n{'=' * 76}\n{message}\n{'=' * 76}", flush=True)


def run(label: str, script: Path) -> None:
    if not script.exists():
        raise FileNotFoundError(f"Generated script not found: {script}")
    log(label)
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)


def replace_exact(text: str, old: str, new: str, expected: int = 1) -> str:
    count = text.count(old)
    if count != expected:
        raise RuntimeError(
            f"Safe generation stopped: expected {expected} occurrence(s) of "
            f"{old!r}; found {count}."
        )
    return text.replace(old, new)


def wide_model_source() -> str:
    return '''\
import tf_keras as keras
from tf_keras import layers


def build_model():
    """Moderately wider detector; output remains (32, 40, 5)."""
    bias = keras.initializers.Constant(0.01)
    inputs = keras.Input(shape=(128, 160, 1), name="grayscale_input")

    x = layers.Conv2D(
        16, 3, strides=2, padding="same", activation="relu",
        use_bias=True, bias_initializer=bias, name="stem_conv",
    )(inputs)
    x = layers.DepthwiseConv2D(
        3, strides=2, padding="same", activation="relu",
        use_bias=True, bias_initializer=bias, name="downsample_depthwise",
    )(x)
    x = layers.Conv2D(
        48, 1, padding="same", activation="relu",
        use_bias=True, bias_initializer=bias, name="pointwise_stem",
    )(x)

    # Keep spatial resolution at 32x40 while increasing feature capacity.
    for block in range(1, 7):
        x = layers.DepthwiseConv2D(
            3, padding="same", activation="relu", use_bias=True,
            bias_initializer=bias, name=f"depthwise_{block}",
        )(x)
        x = layers.Conv2D(
            48, 1, padding="same", activation="relu", use_bias=True,
            bias_initializer=bias, name=f"pointwise_{block}",
        )(x)

    outputs = layers.Conv2D(
        5, 1, padding="same", activation="linear", use_bias=True,
        bias_initializer=bias, name="grid_predictions",
    )(x)
    model = keras.Model(inputs, outputs, name="wider_person_detector")

    # Initialize objectness low, as in the existing baseline architecture.
    kernel, output_bias = model.layers[-1].get_weights()
    output_bias[0] = -4.0
    model.layers[-1].set_weights([kernel, output_bias])
    return model
'''


def generate_scripts() -> None:
    model_text = wide_model_source()
    compile(model_text, str(GENERATED["model"]), "exec")
    GENERATED["model"].write_text(model_text)
    print("Generated:", GENERATED["model"].relative_to(ROOT), flush=True)

    # Trainer: change the data path, run directory, and model builder only.
    trainer_source = MODEL_DIR / "train_fresh_coco_24px.py"
    if not trainer_source.exists():
        raise FileNotFoundError(f"Missing trainer: {trainer_source}")
    trainer = trainer_source.read_text()
    trainer = replace_exact(
        trainer,
        'DATASET = ROOT / "dataset/coco_person_fresh/processed"',
        'DATASET = ROOT / "dataset/coco_person_hardneg/processed"',
    )
    trainer = replace_exact(
        trainer,
        'RUN_DIR = ROOT / "runs/fresh_coco_24px_training"',
        f'RUN_DIR = ROOT / "runs/{RUN_NAME}"',
    )
    trainer = replace_exact(
        trainer,
        "from train_single_slot_detector import build_model",
        "from _auto_wide_model import build_model",
    )
    compile(trainer, str(GENERATED["train"]), "exec")
    GENERATED["train"].write_text(trainer)
    print("Generated:", GENERATED["train"].relative_to(ROOT), flush=True)

    eval_replacements = [
        (
            'DATASET = ROOT / "dataset/coco_person_fresh/processed"',
            'DATASET = ROOT / "dataset/coco_person_hardneg/processed"', 1,
        ),
        (
            '"runs/fresh_coco_24px_training"',
            f'"runs/{RUN_NAME}"', 2,
        ),
    ]
    for script_key, source_name in (("evaluate", "evaluate_fresh_coco_24px.py"),
                                    ("sweep", "sweep_fresh_confidence.py")):
        source = MODEL_DIR / source_name
        if not source.exists():
            raise FileNotFoundError(f"Missing evaluation helper: {source}")
        content = source.read_text()
        for old, new, count in eval_replacements:
            expected = count
            # The confidence-sweep script stores its outputs in a nested
            # confidence_sweep directory, so the model path occurs only once.
            if (
                script_key == "sweep"
                and old == '"runs/fresh_coco_24px_training"'
            ):
                expected = 1
            content = replace_exact(content, old, new, expected)
        compile(content, str(GENERATED[script_key]), "exec")
        GENERATED[script_key].write_text(content)
        print("Generated:", GENERATED[script_key].relative_to(ROOT), flush=True)

    diagnostic_source = MODEL_DIR / "diagnose_fresh_scores.py"
    diagnostic = diagnostic_source.read_text()
    diagnostic = replace_exact(
        diagnostic,
        '"runs/fresh_coco_24px_training"',
        f'"runs/{RUN_NAME}"', 2,
    )
    diagnostic = replace_exact(
        diagnostic,
        "import evaluate_fresh_coco_24px as evaluator",
        "import _auto_eval_wide_expanded as evaluator",
    )
    compile(diagnostic, str(GENERATED["diagnose"]), "exec")
    GENERATED["diagnose"].write_text(diagnostic)
    print("Generated:", GENERATED["diagnose"].relative_to(ROOT), flush=True)

    visualization_source = MODEL_DIR / "visualize_fresh_predictions.py"
    visualization = visualization_source.read_text()
    visualization = replace_exact(
        visualization,
        '"runs/fresh_coco_24px_training',
        f'"runs/{RUN_NAME}', 2,
    )
    visualization = replace_exact(
        visualization,
        "import evaluate_fresh_coco_24px as evaluator",
        "import _auto_eval_wide_expanded as evaluator",
    )
    compile(visualization, str(GENERATED["visualize"]), "exec")
    GENERATED["visualize"].write_text(visualization)
    print("Generated:", GENERATED["visualize"].relative_to(ROOT), flush=True)


def validate_dataset() -> None:
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Expanded dataset not found: {DATASET_DIR}\n"
            "Run your previous pipeline first to create it."
        )
    for split, expected in (("train", 1980), ("val", 300)):
        img_dir = DATASET_DIR / "images" / split
        lab_dir = DATASET_DIR / "labels" / split
        images = {p.stem for p in img_dir.glob("*.png")}
        labels = {p.stem for p in lab_dir.glob("*.txt")}
        if len(images) != expected:
            raise RuntimeError(f"Expected {expected} {split} images; found {len(images)}.")
        if images != labels:
            raise RuntimeError(
                f"{split} IDs mismatch: {len(images-labels)} images lack labels; "
                f"{len(labels-images)} labels lack images."
            )
    print("Dataset check passed: 1,980 train and 300 validation images.", flush=True)


def print_comparison() -> None:
    paths = {
        "original 1,380-image": ROOT / "runs/fresh_coco_24px_training/validation_metrics.json",
        "expanded small model": ROOT / "runs/fresh_coco_hardneg_expanded_training/validation_metrics.json",
        "expanded wider model": RUN_DIR / "validation_metrics.json",
    }
    metrics = {}
    for label, path in paths.items():
        if path.exists():
            metrics[label] = json.loads(path.read_text())
    fields = [
        ("AP50", "ap50_101_point_interpolation"),
        ("Precision @ 0.25", "precision_at_confidence_threshold"),
        ("Recall @ 0.25", "recall_at_confidence_threshold"),
        ("True positives", "true_positives_at_threshold"),
        ("False positives", "false_positives_at_threshold"),
        ("False negatives", "false_negatives_at_threshold"),
    ]
    log("COMPARISON — SAME 300-IMAGE VALIDATION SET")
    print(f"{'Metric':<24}" + "".join(f"{k:>24}" for k in metrics))
    for label, key in fields:
        values = []
        for result in metrics.values():
            value = result.get(key, "n/a")
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        print(f"{label:<24}" + "".join(f"{v:>24}" for v in values))


def main() -> None:
    if not (MODEL_DIR / "train_fresh_coco_24px.py").exists():
        raise SystemExit("Run this script from inside your Colibry project, in scripts/model/.")
    if RUN_DIR.exists():
        raise SystemExit(
            f"Output directory already exists: {RUN_DIR}\n"
            "No files were overwritten. Rename/archive it if you intend a fresh run."
        )
    validate_dataset()
    generate_scripts()
    run("TRAIN — WIDER MODEL WITH ORIGINAL GIoU LOSS", GENERATED["train"])
    if not (RUN_DIR / "visible_person_detector.h5").exists():
        raise RuntimeError("Training ended without saving the model.")
    run("DETECTION EVALUATION", GENERATED["evaluate"])
    run("CONFIDENCE THRESHOLD SWEEP", GENERATED["sweep"])
    run("OBJECTNESS SCORE DIAGNOSTICS", GENERATED["diagnose"])
    run("CREATE SIX-IMAGE VISUALIZATION", GENERATED["visualize"])
    print_comparison()
    log("WIDER-MODEL PIPELINE COMPLETE")
    print("Model:", RUN_DIR / "visible_person_detector.h5")
    print("Metrics:", RUN_DIR / "validation_metrics.json")
    print("Sweep:", RUN_DIR / "confidence_sweep/threshold_sweep.json")
    print("Diagnostics:", RUN_DIR / "score_diagnostics.json")
    print("Visualization:", RUN_DIR / "visualizations/visible_person_examples.png")


if __name__ == "__main__":
    main()
