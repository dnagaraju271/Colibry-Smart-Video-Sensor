#!/usr/bin/env python3
"""Python copy of the firmware detection step (edgeguard_postproc.c).

Same integer maths as collect_candidates() + run_nms(): sigmoid lookup table,
threshold on raw objectness, box decode, greedy NMS with strict "IoU > pct"
and the "mostly contained" duplicate test. Used to tune NMS settings offline on
TFLite outputs before changing app_config.h.
"""
import math

import numpy as np

IMG_W, IMG_H, GRID_W, GRID_H = 160, 120, 40, 30
CELL_W, CELL_H = IMG_W // GRID_W, IMG_H // GRID_H
MAX_CAND, MAX_DETS = 48, 16


def sigmoid_lut(scale, zp):
    lut = []
    for q in range(256):
        x = max(-30.0, min(30.0, (q - zp) * scale))
        lut.append(int(255.0 / (1.0 + math.exp(-x)) + 0.5))
    return lut


def candidates(raw, scale, zp, score_thr=0.5, min_h=12):
    """raw: (30, 40, 5) uint8 NNPA/TFLite output. Returns [(x0,y0,x1,y1,score_u8)]."""
    lut = sigmoid_lut(scale, zp)
    thr = int(score_thr * 255 + 0.5)
    q_thr = next((q for q in range(256) if lut[q] >= thr), 255)
    cand = []
    for r in range(GRID_H):
        for c in range(GRID_W):
            q = int(raw[r, c, 0])
            if q < q_thr:
                continue
            cx = c * CELL_W + (lut[raw[r, c, 1]] * CELL_W + 127) // 255
            cy = r * CELL_H + (lut[raw[r, c, 2]] * CELL_H + 127) // 255
            w = (lut[raw[r, c, 3]] * IMG_W + 127) // 255
            h = (lut[raw[r, c, 4]] * IMG_H + 127) // 255
            if h < min_h or w < 2:
                continue
            b = (min(max(cx - w // 2, 0), IMG_W), min(max(cy - h // 2, 0), IMG_H),
                 min(max(cx + (w + 1) // 2, 0), IMG_W), min(max(cy + (h + 1) // 2, 0), IMG_H), lut[q])
            if len(cand) < MAX_CAND:
                cand.append(b)
            else:
                k = min(range(len(cand)), key=lambda i: cand[i][4])
                if b[4] > cand[k][4]:
                    cand[k] = b
    return cand


def _inter(a, b):
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return 0 if ix1 <= ix0 or iy1 <= iy0 else (ix1 - ix0) * (iy1 - iy0)


def _area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def iou_exceeds(a, b, pct):
    inter = _inter(a, b)
    uni = _area(a) + _area(b) - inter
    return inter > 0 and uni > 0 and inter * 100 > pct * uni


def mostly_contained(a, b, pct):
    inter = _inter(a, b)
    smaller = min(_area(a), _area(b))
    return inter > 0 and smaller > 0 and inter * 100 > pct * smaller


def nms(cand, nms_iou=50, contain=70):
    # stable insertion sort, descending score (same order as the C code)
    order = []
    for b in cand:
        j = len(order)
        while j > 0 and order[j - 1][4] < b[4]:
            j -= 1
        order.insert(j, b)
    dets = []
    for b in order:
        if len(dets) >= MAX_DETS:
            break
        if any(iou_exceeds(b, d, nms_iou) or (contain and mostly_contained(b, d, contain)) for d in dets):
            continue
        dets.append(b)
    return dets


def overlap_stats(a, b):
    """(IoU %, intersection / smaller area %) for reporting why boxes did not merge."""
    inter = _inter(a, b)
    uni = _area(a) + _area(b) - inter
    return (100 * inter / uni if uni else 0.0, 100 * inter / min(_area(a), _area(b)) if inter else 0.0)


def load_interpreter(model):
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
    except ImportError:
        import tensorflow as tf  # type: ignore
        Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=str(model))
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    scale, zp = o["quantization"]

    def run(img):
        it.set_tensor(i["index"], np.asarray(img, np.uint8)[None, :, :, None])
        it.invoke()
        return it.get_tensor(o["index"])[0]

    return run, scale, zp
