/*
 * Output quantization of models/edgeguard_aidge_v2_board128_int8.nnpa (2026-12-20):
 * edgeguard_aidge_v2 weights, official aidge_export_colibry int8 flow (Aidge 0.10.0.post3,
 * quantize_network, Clipping.MAX), calibrated on 128 board-camera TRAIN frames only
 * (tools/aidge/board_eval.py run --calib board128). Same .nnpa size and cycles as
 * aidge_v2_official (18,112 B, 1,269,976 cycles); only the quantization scales differ.
 * NNPA output byte = int8 + 128; real = (byte - 128) * EG_OUT_SCALE.
 */
#ifndef EDGEGUARD_MODEL_PARAMS_H
#define EDGEGUARD_MODEL_PARAMS_H

#define EG_MODEL_PARAMS_GENERATED 1
#define EG_MODEL_NAME            "edgeguard_aidge_v2_board128_int8"
#define EG_OUT_SCALE             0.138136134f
#define EG_OUT_ZERO_POINT        128
#define EG_OFMAP_LAYOUT          EG_LAYOUT_HWC_PAD8
#define EG_MODEL_NNPA_MD5        "775d8e94bdba47244ac0bd9a27ae713f"

#endif /* EDGEGUARD_MODEL_PARAMS_H */
