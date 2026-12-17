#!/bin/bash
# edgeguard_aidge_v2: training -> float ONNX -> AIDGE PTQ (uint8 QDQ) -> .nnpa,
# plus the official aidge_export_colibry int8 export, then the board-val
# comparison with aidge_v1. Each step logs to $W/pipeline.log; `STEP <name> OK`
# lines mark progress. Re-running skips the training if best_board.weights.h5
# and report.json already exist.
#   nohup tools/aidge/run_v2_pipeline.sh > ~/edgeguard_data/aidge_work/v2/pipeline.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
FW=$PWD
D=~/edgeguard_data/board_cam_v1
R=~/edgeguard_data/runs/aidge_v2_float
W=~/edgeguard_data/aidge_work/v2
W1=~/edgeguard_data/aidge_work
CNN=~/colibry-cnn-env/bin/python
AIDGE=~/venvs/aidge/bin/python
OFF=~/venvs/aidge/aidge_export_colibry/.venv/bin/python
mkdir -p $W $R
step() { echo "STEP $1 OK $(date +%H:%M:%S)"; }

if [ ! -f $R/report.json ]; then
  $CNN training/train_edgeguard_v2.py --dataset $D --out $R --epochs ${EPOCHS:-16} --lr 3e-4 \
      --init models/edgeguard_aidge_v1.weights.h5
fi
step train

cp $R/best_board.weights.h5 models/edgeguard_aidge_v2.weights.h5
cp $R/edgeguard_detector.keras models/edgeguard_aidge_v2.keras
cp $R/history.csv models/edgeguard_aidge_v2_train_history.csv
cp $R/board_f1.jsonl models/edgeguard_aidge_v2_board_f1.jsonl
cp $R/report.json models/edgeguard_aidge_v2_train_report.json
$CNN tools/aidge/keras_to_onnx.py dump $R/best_board.weights.h5 $W/weights.npz
$AIDGE tools/aidge/keras_to_onnx.py build $W/weights.npz models/edgeguard_aidge_v2_float.onnx
step onnx

$AIDGE tools/aidge/aidge_ptq.py models/edgeguard_aidge_v2_float.onnx models/edgeguard_aidge_v2_uint8_qdq.onnx \
    --calib $D/images/train --n 64 --check 4
step ptq

for k in float:aidge_float:edgeguard_aidge_v2_float.onnx qdq:onnx:edgeguard_aidge_v2_uint8_qdq.onnx; do
  IFS=: read tag kind f <<< "$k"
  $AIDGE tools/aidge/predict.py --kind $kind --model models/$f --images $D/images/val --out $W/raw_$tag.npz
done
$AIDGE tools/aidge/predict.py --kind aidge_fakequant --model models/edgeguard_aidge_v2_float.onnx \
    --calib $D/images/train --n 64 --images $D/images/val --out $W/raw_fakequant.npz
step predict

(cd models && uvx --offline --python 3.12 --from colibry-npu nnpa-compiler edgeguard_aidge_v2_uint8_qdq.onnx \
    --verbose -sfin 255 > edgeguard_aidge_v2_nnpa_compiler.txt 2>&1)
grep -a -E 'bytes|cycles|uJ|fits' models/edgeguard_aidge_v2_nnpa_compiler.txt | tail -5
python3 tools/aidge/gen_model_params_aidge.py models/edgeguard_aidge_v2_uint8_qdq.qparams.json \
    --name edgeguard_aidge_v2_uint8 --layout HWC_PAD8 --out model_params_aidge_v2.h
step nnpa

$OFF tools/aidge/export_colibry_official.py models/edgeguard_aidge_v2_float.onnx --calib $D/images/train --n 64 \
    --out $W/official/official_export --val $D/images/val --raw-out $W/raw_official_int8.npz \
    > $W/official_export.log 2>&1
cp $W/official/official_export/dnn/aidge_model_bitstream.nnpa models/edgeguard_aidge_v2_official_int8.nnpa
cp $W/official/official_export_qparams.json models/edgeguard_aidge_v2_official_int8.qparams.json
grep -a -v '│\|┌\|└\|Exporting node\|%|' $W/official_export.log | grep -a 'INFO\|NOTICE\|WARN' \
    > models/edgeguard_aidge_v2_official_export_log.txt
grep -a -E 'sfin|scaling_din|bytes|cycles|uJ|fits' models/edgeguard_aidge_v2_official_export_log.txt
python3 tools/aidge/gen_model_params_aidge.py models/edgeguard_aidge_v2_official_int8.qparams.json \
    --name edgeguard_aidge_v2_official_int8 --layout HWC_PAD8 --out model_params_aidge_v2_official.h
step official

$CNN tools/aidge/eval_raw.py --dataset $D \
    --raw aidge_v1_float=$W1/raw_aidge_v1_float.npz aidge_v1_uint8_qdq=$W1/raw_aidge_v1_qdq.npz \
          aidge_v1_official_int8=$W1/raw_official_int8.npz \
          aidge_v2_float=$W/raw_float.npz aidge_v2_uint8_aidge=$W/raw_fakequant.npz \
          aidge_v2_uint8_qdq=$W/raw_qdq.npz aidge_v2_official_int8=$W/raw_official_int8.npz \
    --tflite v2_uint8=models/edgeguard_v2_uint8.tflite --out models/edgeguard_aidge_v2_eval.json
step eval
md5sum models/edgeguard_aidge_v2_uint8_qdq.onnx.nnpa models/edgeguard_aidge_v2_official_int8.nnpa
echo "PIPELINE DONE $(date +%H:%M:%S)"
