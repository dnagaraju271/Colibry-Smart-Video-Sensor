#!/usr/bin/env python3
"""Benchmark a pretrained EfficientDet-Lite0 person detector on fresh COCO val2017 images.

Uses COCO val2017, not the existing custom validation images sampled from train2017,
so this benchmark avoids evaluating the pretrained COCO model on its training split.
Also evaluates the original small custom detector on exactly the same 300 images.
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict, Counter
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import tensorflow as tf
import tf_keras as keras
from PIL import Image, ImageDraw, ImageFont
import ijson

ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "dataset/downloads/coco2017"
ANNOTATIONS_ZIP = RAW_ROOT / "annotations_trainval2017.zip"
VAL_JSON = RAW_ROOT / "annotations/instances_val2017.json"
CACHE = RAW_ROOT / "individual_val_images"
BENCH_DATA = ROOT / "dataset/pretrained_teacher_benchmark/processed"
MANIFEST = ROOT / "dataset/pretrained_teacher_benchmark/manifest.csv"
MODEL_PATH = ROOT / "models/pretrained/efficientdet_lite0.tflite"
RUN_DIR = ROOT / "runs/pretrained_teacher_benchmark"
BASELINE_MODEL = ROOT / "runs/fresh_coco_24px_training/visible_person_detector.h5"
EFFICIENTDET_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/models/tflite/"
    "task_library/object_detection/rpi/"
    "lite-model_efficientdet_lite0_detection_metadata_1.tflite"
)
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
MIN_HEIGHT_PX = 24
IMG_W, IMG_H = 160, 128
N_POSITIVE, N_NEGATIVE = 250, 50
SEED = 20261013
SCORE_THRESHOLDS = [0.01, 0.05, 0.10, 0.25, 0.40, 0.50]


def download_http(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    req = Request(url, headers={"User-Agent": "ColibryTeacherBenchmark/1.0"})
    last_error = None
    for attempt in range(4):
        try:
            with urlopen(req, timeout=120) as resp, partial.open("wb") as out:
                shutil.copyfileobj(resp, out)
            if partial.stat().st_size < 1000:
                raise RuntimeError("Downloaded file is unexpectedly small")
            partial.replace(path)
            return
        except Exception as exc:
            last_error = exc
            time.sleep(attempt + 1)
    raise RuntimeError(f"Download failed: {url}: {last_error}")


def ensure_annotations() -> None:
    if VAL_JSON.exists():
        return
    if not ANNOTATIONS_ZIP.exists():
        print("Downloading COCO train/validation annotations...")
        download_http(ANNOTATIONS_URL, ANNOTATIONS_ZIP)
    VAL_JSON.parent.mkdir(parents=True, exist_ok=True)
    print("Extracting instances_val2017.json...")
    with zipfile.ZipFile(ANNOTATIONS_ZIP) as zf:
        member = "annotations/instances_val2017.json"
        if member not in zf.namelist():
            raise RuntimeError(f"{member} not found inside {ANNOTATIONS_ZIP}")
        with zf.open(member) as src, VAL_JSON.open("wb") as dst:
            shutil.copyfileobj(src, dst)


def collect_annotation_data():
    ensure_annotations()
    print("Reading COCO val2017 image metadata...")
    image_info = {}
    with VAL_JSON.open("rb") as f:
        for rec in ijson.items(f, "images.item"):
            image_info[int(rec["id"])] = {
                "file_name": rec["file_name"],
                "width": int(rec["width"]),
                "height": int(rec["height"]),
            }

    boxes_by_image = defaultdict(list)
    crowd_ids = set()
    print("Selecting people at least 24 pixels tall after 160x128 resize...")
    with VAL_JSON.open("rb") as f:
        for ann in ijson.items(f, "annotations.item"):
            if int(ann.get("category_id", -1)) != 1:
                continue
            iid = int(ann["image_id"])
            info = image_info.get(iid)
            if info is None:
                continue
            if int(ann.get("iscrowd", 0)) == 1:
                crowd_ids.add(iid)
                continue
            iw, ih = float(info["width"]), float(info["height"])
            x, y, bw, bh = map(float, ann["bbox"])
            if iw <= 0 or ih <= 0 or bw <= 0 or bh <= 0:
                continue
            x1 = max(0.0, x) / iw
            y1 = max(0.0, y) / ih
            x2 = min(iw, x + bw) / iw
            y2 = min(ih, y + bh) / ih
            if x2 <= x1 or y2 <= y1:
                continue
            if (y2 - y1) * IMG_H < MIN_HEIGHT_PX:
                continue
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            boxes_by_image[iid].append((cx, cy, x2 - x1, y2 - y1))

    positive = [i for i, b in boxes_by_image.items() if b and i not in crowd_ids]
    negative = [
        i for i in image_info
        if i not in boxes_by_image and i not in crowd_ids
    ]
    rng = random.Random(SEED)
    rng.shuffle(positive)
    rng.shuffle(negative)
    if len(positive) < N_POSITIVE or len(negative) < N_NEGATIVE:
        raise RuntimeError(
            f"Insufficient COCO val candidates: positives={len(positive)}, "
            f"negatives={len(negative)}"
        )
    ids = positive[:N_POSITIVE] + negative[:N_NEGATIVE]
    rng.shuffle(ids)
    print(f"Selected {N_POSITIVE} positive and {N_NEGATIVE} negative unseen val2017 images.")
    return image_info, boxes_by_image, ids


def prepare_validation_data():
    if MANIFEST.exists():
        print("Reusing existing teacher benchmark dataset:", MANIFEST)
        with MANIFEST.open(newline="") as f:
            rows = list(csv.DictReader(f))
        return rows

    image_info, boxes_by_image, ids = collect_annotation_data()
    (BENCH_DATA / "images/val").mkdir(parents=True, exist_ok=True)
    (BENCH_DATA / "labels/val").mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []

    def one(iid):
        info = image_info[iid]
        filename = info["file_name"]
        cached = CACHE / filename
        if not cached.exists() or cached.stat().st_size < 1000:
            download_http(f"http://images.cocodataset.org/val2017/{filename}", cached)
        out_id = f"{iid:012d}"
        image_path = BENCH_DATA / "images/val" / f"{out_id}.png"
        label_path = BENCH_DATA / "labels/val" / f"{out_id}.txt"
        with Image.open(cached) as im:
            gray = im.convert("L").resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
            gray.save(image_path, format="PNG")
        lines = ["0 " + " ".join(f"{v:.7f}" for v in box) for box in boxes_by_image.get(iid, [])]
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        return {
            "image_id": out_id,
            "split": "val",
            "file_name": filename,
            "eligible_boxes": len(boxes_by_image.get(iid, [])),
        }

    print("Downloading and preparing 300 benchmark images...")
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(one, iid): iid for iid in ids}
        for idx, future in enumerate(as_completed(futures), 1):
            try:
                rows.append(future.result())
            except Exception as exc:
                errors.append(f"{futures[future]}: {exc}")
            if idx % 50 == 0 or idx == len(ids):
                print(f"Prepared {idx}/{len(ids)} images")
    if errors:
        raise RuntimeError("Dataset preparation had errors:\n" + "\n".join(errors[:8]))

    rows.sort(key=lambda r: r["image_id"])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "split", "file_name", "eligible_boxes"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "source": "COCO 2017 validation split; not used for COCO train training",
        "images": len(rows),
        "positive_images": sum(int(r["eligible_boxes"]) > 0 for r in rows),
        "negative_images": sum(int(r["eligible_boxes"]) == 0 for r in rows),
        "eligible_ground_truth_boxes": sum(int(r["eligible_boxes"]) for r in rows),
        "min_person_height_px": MIN_HEIGHT_PX,
        "input_gray_size": [IMG_W, IMG_H],
    }
    (MANIFEST.parent / "preparation_summary.json").write_text(json.dumps(summary, indent=2))
    print("Dataset summary:", json.dumps(summary, indent=2))
    return rows


def load_eval_arrays(rows):
    images, gt = {}, {}
    image_dir = BENCH_DATA / "images/val"
    label_dir = BENCH_DATA / "labels/val"
    for row in rows:
        iid = row["image_id"]
        ip = image_dir / f"{iid}.png"
        lp = label_dir / f"{iid}.txt"
        with Image.open(ip) as im:
            gray = np.asarray(im.convert("L"), dtype=np.uint8)
        if gray.shape != (IMG_H, IMG_W):
            raise ValueError(f"Unexpected image size {gray.shape}: {ip}")
        images[iid] = gray
        boxes = []
        content = lp.read_text().strip()
        if content:
            for line in content.splitlines():
                cls, cx, cy, w, h = map(float, line.split())
                if int(cls) != 0 or h * IMG_H < MIN_HEIGHT_PX:
                    continue
                boxes.append([
                    max(0.0, cx - w/2), max(0.0, cy - h/2),
                    min(1.0, cx + w/2), min(1.0, cy + h/2),
                ])
        gt[iid] = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return images, gt


def box_iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2-x1) * np.maximum(0, y2-y1)
    area1 = max(0, box[2]-box[0]) * max(0, box[3]-box[1])
    area2 = np.maximum(0, boxes[:, 2]-boxes[:, 0]) * np.maximum(0, boxes[:, 3]-boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-9)


def metrics(predictions, gt, threshold):
    n_gt = sum(len(b) for b in gt.values())
    ranked = sorted(
        [(float(s), iid, b) for iid, (boxes, scores) in predictions.items()
         for b, s in zip(boxes, scores)],
        key=lambda item: item[0], reverse=True,
    )
    matched = {iid: np.zeros(len(boxes), dtype=bool) for iid, boxes in gt.items()}
    tp_curve, fp_curve = [], []
    for score, iid, box in ranked:
        unmatched = np.flatnonzero(~matched[iid])
        if not len(unmatched):
            tp_curve.append(0); fp_curve.append(1); continue
        overlaps = box_iou(box, gt[iid])
        best = int(unmatched[np.argmax(overlaps[unmatched])])
        if overlaps[best] >= 0.5:
            matched[iid][best] = True
            tp_curve.append(1); fp_curve.append(0)
        else:
            tp_curve.append(0); fp_curve.append(1)

    if ranked and n_gt:
        tpc = np.cumsum(tp_curve); fpc = np.cumsum(fp_curve)
        rc = tpc / n_gt; pc = tpc / np.maximum(tpc + fpc, 1)
        ap = float(np.mean([
            np.max(pc[rc >= r]) if np.any(rc >= r) else 0.0
            for r in np.linspace(0, 1, 101)
        ]))
    else:
        ap = 0.0

    tp = fp = fn = 0
    for iid, (boxes, scores) in predictions.items():
        g = gt[iid]
        m = np.zeros(len(g), dtype=bool)
        sel = np.flatnonzero(scores >= threshold)
        sel = sel[np.argsort(scores[sel])[::-1]]
        for idx in sel:
            unmatched = np.flatnonzero(~m)
            if not len(unmatched):
                fp += 1; continue
            overlaps = box_iou(boxes[idx], g)
            best = int(unmatched[np.argmax(overlaps[unmatched])])
            if overlaps[best] >= 0.5:
                m[best] = True; tp += 1
            else:
                fp += 1
        fn += int((~m).sum())
    return {
        "confidence_threshold": float(threshold),
        "ap50_101_point_interpolation": ap,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "ground_truth_boxes": n_gt,
        "validation_images": len(gt),
    }


def decode_custom_model(model, images, image_ids):
    sys.path.insert(0, str(ROOT / "scripts/model"))
    import evaluate_fresh_coco_24px as custom_eval
    x = np.stack([images[iid] for iid in image_ids]).astype(np.float32)[..., None] / 255.0
    outputs = model.predict(x, batch_size=8, verbose=1)
    return {iid: custom_eval.decode_and_nms(o) for iid, o in zip(image_ids, outputs)}


def ensure_teacher_model():
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = MODEL_PATH.with_suffix(".tflite.part")
    print("Downloading official EfficientDet-Lite0 TFLite model...")
    # curl follows Google Storage redirects and validates HTTPS certificates.
    subprocess.run(["curl", "-fL", "--retry", "3", EFFICIENTDET_URL, "-o", str(temp)], check=True)
    if temp.stat().st_size < 1_000_000:
        raise RuntimeError("Downloaded TFLite model is unexpectedly small or invalid.")
    temp.replace(MODEL_PATH)
    print("Model downloaded:", MODEL_PATH, f"({MODEL_PATH.stat().st_size/1e6:.2f} MB)")


def dequantize(values, detail):
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.integer):
        scale, zero = detail.get("quantization", (0.0, 0))
        if scale:
            return (arr.astype(np.float32) - float(zero)) * float(scale)
    return arr.astype(np.float32)


def get_teacher_outputs(interpreter, input_gray):
    input_detail = interpreter.get_input_details()[0]
    _, in_h, in_w, in_ch = map(int, input_detail["shape"])
    if in_ch != 3:
        raise RuntimeError(f"Expected 3-channel RGB input, got {input_detail['shape']}")

    pil = Image.fromarray(input_gray, mode="L").convert("RGB")
    # Resize exactly to the model input. Normalized xy coordinates still map
    # to the resized input because both axes are scaled independently.
    pil = pil.resize((in_w, in_h), Image.Resampling.BILINEAR)
    pixels = np.asarray(pil, dtype=np.uint8)[None, ...]
    dtype = input_detail["dtype"]
    if dtype == np.uint8:
        tensor = pixels
    elif dtype == np.int8:
        scale, zero = input_detail.get("quantization", (0.0, 0))
        if not scale:
            raise RuntimeError("Int8 input tensor has no quantization scale")
        real = pixels.astype(np.float32) / 255.0 if scale < 0.1 else pixels.astype(np.float32)
        q = np.rint(real / scale + zero)
        tensor = np.clip(q, -128, 127).astype(np.int8)
    elif dtype == np.float32:
        tensor = pixels.astype(np.float32) / 255.0
    else:
        raise RuntimeError(f"Unsupported EfficientDet input dtype: {dtype}")

    interpreter.set_tensor(input_detail["index"], tensor)
    interpreter.invoke()
    details = sorted(interpreter.get_output_details(), key=lambda d: d["index"])
    arrays = [(d, dequantize(interpreter.get_tensor(d["index"]), d)) for d in details]
    print("TFLite input:", input_detail["shape"], input_detail["dtype"])
    print("TFLite outputs:", [(d["name"], list(d["shape"]), str(d["dtype"])) for d in details])

    # Identify boxes by [1, N, 4], count by scalar, and the remaining vectors
    # as class IDs and scores (standard TFLite Detection_PostProcess order).
    boxes_item = next(((d, a) for d, a in arrays if a.ndim == 3 and a.shape[-1] == 4), None)
    if boxes_item is None:
        raise RuntimeError("Cannot identify detection_boxes output tensor.")
    boxes_d, boxes_arr = boxes_item
    boxes_all = boxes_arr.reshape(-1, 4)
    vector_items = [(d, a.reshape(-1)) for d, a in arrays if d["index"] != boxes_d["index"]]
    count_item = next(((d, a) for d, a in vector_items if a.size == 1), None)
    if count_item:
        n = int(np.clip(round(float(count_item[1][0])), 0, len(boxes_all)))
    else:
        n = len(boxes_all)
    vectors = [(d, a) for d, a in vector_items if d["index"] != (count_item[0]["index"] if count_item else -1) and a.size > 1]
    if len(vectors) < 2:
        raise RuntimeError("Cannot identify detection_classes and detection_scores outputs.")

    def named(items, keyword):
        return next((item for item in items if keyword in item[0]["name"].lower()), None)
    class_item = named(vectors, "class")
    score_item = named(vectors, "score")
    if class_item is None or score_item is None:
        vectors = sorted(vectors, key=lambda item: item[0]["index"])
        class_item = vectors[0]
        score_item = vectors[1]

    classes = class_item[1][:n]
    scores = score_item[1][:n]
    boxes_out = boxes_all[:n]
    # EfficientDet-Lite0 task metadata uses class index 0 for person.
    person = np.isclose(classes, 0.0)
    boxes_out, scores = boxes_out[person], scores[person]

    # TFLite boxes are [ymin,xmin,ymax,xmax]. Convert to normalized xyxy.
    boxes_out = boxes_out[:, [1, 0, 3, 2]]
    boxes_out = np.clip(boxes_out, 0.0, 1.0)
    valid = (
        (boxes_out[:, 2] > boxes_out[:, 0])
        & (boxes_out[:, 3] > boxes_out[:, 1])
        & ((boxes_out[:, 3] - boxes_out[:, 1]) * IMG_H >= MIN_HEIGHT_PX)
        & (scores >= 0.001)
    )
    return boxes_out[valid], scores[valid], classes


def image_match_stats(gt, boxes, scores, threshold=0.25):
    selected = np.flatnonzero(scores >= threshold)
    selected = selected[np.argsort(scores[selected])[::-1]]
    matched = np.zeros(len(gt), dtype=bool)
    tp = fp = 0
    for idx in selected:
        unmatched = np.flatnonzero(~matched)
        if not len(unmatched):
            fp += 1; continue
        ious = box_iou(boxes[idx], gt)
        best = int(unmatched[np.argmax(ious[unmatched])])
        if ious[best] >= 0.5:
            matched[best] = True; tp += 1
        else:
            fp += 1
    return {"tp": tp, "fp": fp, "fn": int((~matched).sum())}


def draw_visualization(images, gt, base_preds, teacher_preds, output_path):
    record_items = []
    for iid in images:
        bg, bs = base_preds[iid]
        tg, ts = teacher_preds[iid]
        base_stats = image_match_stats(gt[iid], bg, bs)
        teacher_stats = image_match_stats(gt[iid], tg, ts)
        record_items.append({
            "id": iid, "base_stats": base_stats, "teacher_stats": teacher_stats,
        })
    positives = [r for r in record_items if len(gt[r["id"]])]
    negatives = [r for r in record_items if not len(gt[r["id"]])]
    chosen = []
    ranks = [
        sorted(positives, key=lambda r: (-r["teacher_stats"]["tp"], r["teacher_stats"]["fp"])),
        sorted(positives, key=lambda r: (-r["teacher_stats"]["fp"], -r["teacher_stats"]["fn"])),
        sorted(positives, key=lambda r: (-r["base_stats"]["fp"], -r["base_stats"]["fn"])),
    ]
    for ranking in ranks:
        item = next((r for r in ranking if r not in chosen), None)
        if item:
            chosen.append(item)
    for item in sorted(negatives, key=lambda r: -r["teacher_stats"]["fp"]):
        if item not in chosen:
            chosen.append(item)
        if len(chosen) >= 6:
            break
    for item in sorted(record_items, key=lambda r: -r["teacher_stats"]["fp"]):
        if item not in chosen:
            chosen.append(item)
        if len(chosen) >= 6:
            break

    panel_w, panel_h = 320, 256
    title_h, row_h = 26, panel_h + 38
    canvas = Image.new("RGB", (panel_w * 6, title_h + row_h * 2), (28, 28, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 7), "COCO val2017 unseen benchmark | green=ground truth | red=predictions at score >=0.25", fill="white", font=font)

    for idx, record in enumerate(chosen):
        col, row = (idx % 3) * 2, idx // 3
        iid = record["id"]
        for model_offset, label, preds, stats in [
            (0, "Custom baseline", base_preds[iid], record["base_stats"]),
            (1, "EfficientDet-Lite0", teacher_preds[iid], record["teacher_stats"]),
        ]:
            tile_x = col * (panel_w // 2) + model_offset * panel_w
            tile_y = title_h + row * row_h
            # two panels per example; each panel is 160x128 enlarged 2x.
            image = Image.fromarray(images[iid]).convert("RGB").resize((panel_w, panel_h), Image.Resampling.NEAREST)
            draw.text((tile_x + 5, tile_y + 4), f"{iid} {label} TP{stats['tp']} FP{stats['fp']} FN{stats['fn']}", fill="white", font=font)
            canvas.paste(image, (tile_x, tile_y + 18))
            d = ImageDraw.Draw(canvas)
            for b in gt[iid]:
                x1,y1,x2,y2 = b
                d.rectangle((tile_x+x1*panel_w,tile_y+18+y1*panel_h,tile_x+x2*panel_w,tile_y+18+y2*panel_h), outline=(0,255,0), width=2)
            boxes, scores = preds
            inds = np.flatnonzero(scores >= 0.25)
            inds = inds[np.argsort(scores[inds])[::-1]][:10]
            for j in inds:
                x1,y1,x2,y2 = boxes[j]
                d.rectangle((tile_x+x1*panel_w,tile_y+18+y1*panel_h,tile_x+x2*panel_w,tile_y+18+y2*panel_h), outline=(255,35,35), width=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main():
    if RUN_DIR.exists() and (RUN_DIR / "metrics.json").exists():
        raise FileExistsError(f"{RUN_DIR} already contains a completed run. Results not overwritten.")
    rows = prepare_validation_data()
    images, gt = load_eval_arrays(rows)
    ids = sorted(images)
    print(f"Benchmark images: {len(ids)}; eligible GT boxes: {sum(len(v) for v in gt.values())}")

    if not BASELINE_MODEL.exists():
        raise FileNotFoundError(f"Baseline model not found: {BASELINE_MODEL}")
    sys.path.insert(0, str(ROOT / "scripts/model"))
    import evaluate_fresh_coco_24px as custom_eval

    print("Loading original custom model...")
    baseline_model = keras.models.load_model(str(BASELINE_MODEL), compile=False)
    baseline_predictions = decode_custom_model(baseline_model, images, ids)

    ensure_teacher_model()
    print("Loading pretrained EfficientDet-Lite0 TFLite model...")
    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH), num_threads=4)
    interpreter.allocate_tensors()
    print("Running pretrained model on held-out COCO val2017 images...")
    teacher_predictions = {}
    observed_classes = Counter()
    for idx, iid in enumerate(ids, 1):
        boxes, scores, class_ids = get_teacher_outputs(interpreter, images[iid])
        observed_classes.update(np.asarray(class_ids).astype(int).tolist())
        teacher_predictions[iid] = (boxes, scores)
        if idx % 50 == 0 or idx == len(ids):
            print(f"Inferred {idx}/{len(ids)} images")
    print("Raw returned class-ID histogram (first-class parsing check):", dict(observed_classes))

    result = {
        "dataset_note": "COCO val2017 images; distinct official validation split, not COCO train2017.",
        "min_person_height_px": MIN_HEIGHT_PX,
        "validation_images": len(ids),
        "ground_truth_boxes": sum(len(v) for v in gt.values()),
        "baseline_model": str(BASELINE_MODEL),
        "teacher_model": str(MODEL_PATH),
        "evaluations": {},
        "threshold_sweeps": {},
        "classes_histogram": dict(observed_classes),
    }
    for name, predictions in [
        ("custom_baseline", baseline_predictions),
        ("efficientdet_lite0_teacher", teacher_predictions),
    ]:
        result["evaluations"][name] = metrics(predictions, gt, 0.25)
        result["threshold_sweeps"][name] = [metrics(predictions, gt, t) for t in SCORE_THRESHOLDS]

    print("\n=== SAME-IMAGE PRETRAINED TEACHER BENCHMARK ===")
    for name, m in result["evaluations"].items():
        print(f"\n{name}")
        for k, v in m.items():
            print(f"  {k}: {v}")
        print("  confidence sweep:")
        for row in result["threshold_sweeps"][name]:
            print(
                f"    t={row['confidence_threshold']:.2f} "
                f"P={row['precision']:.4f} R={row['recall']:.4f} "
                f"TP={row['true_positives']} FP={row['false_positives']} "
                f"FN={row['false_negatives']} AP50={row['ap50_101_point_interpolation']:.5f}"
            )

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "metrics.json").write_text(json.dumps(result, indent=2))
    draw_visualization(
        images, gt, baseline_predictions, teacher_predictions,
        RUN_DIR / "visualizations/teacher_vs_baseline.png",
    )
    print("\n=== PRETRAINED TEACHER BENCHMARK COMPLETE ===")
    print("Metrics:", RUN_DIR / "metrics.json")
    print("Visualization:", RUN_DIR / "visualizations/teacher_vs_baseline.png")
    print("This is a software benchmark only; no Colibry NPU compile or board inference was performed.")


if __name__ == "__main__":
    main()
