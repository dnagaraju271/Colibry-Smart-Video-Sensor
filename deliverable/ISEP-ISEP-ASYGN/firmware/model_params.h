/* Output quantization of the shipped model bin/edgeguard_aidge_v2_official_int8.nnpa
 * (Aidge PTQ int8 + aidge_export_colibry; EdgeGuard_Aidge.ipynb, step 5).
 * NNPA output byte = int8 + 128; real value = (byte - EG_OUT_ZERO_POINT) * EG_OUT_SCALE.
 * EG_MODEL_NNPA_MD5 names the .nnpa these values belong to: every "make all" checks
 * it (make check_model), and the notebook checks EG_OUT_SCALE against Aidge.
 * A different .nnpa needs new values here.                                          */
#ifndef EDGEGUARD_MODEL_PARAMS_H
#define EDGEGUARD_MODEL_PARAMS_H

#define EG_MODEL_PARAMS_GENERATED 1
#define EG_MODEL_NAME            "edgeguard_aidge_v2_official_int8"
#define EG_OUT_SCALE             0.135583282f
#define EG_OUT_ZERO_POINT        128
#define EG_OFMAP_LAYOUT          EG_LAYOUT_HWC_PAD8
#define EG_MODEL_NNPA_MD5        "bcc426cf264a4e50026d5eb508273afb"

#endif /* EDGEGUARD_MODEL_PARAMS_H */
