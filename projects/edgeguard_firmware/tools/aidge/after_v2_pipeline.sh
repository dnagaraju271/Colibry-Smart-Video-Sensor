#!/bin/bash
# Waits for tools/aidge/run_v2_pipeline.sh, then builds the edgeguard_aidge_v2
# firmware and appends the results + flash commands to the bridge.
#   nohup tools/aidge/after_v2_pipeline.sh > ~/edgeguard_data/aidge_work/v2/after.log 2>&1 &
cd "$(dirname "$0")/../.."
W=~/edgeguard_data/aidge_work/v2
while pgrep -f run_v2_pipeline.sh > /dev/null; do sleep 60; done
OUT=$W/morning_v2.md
{
  echo "## edgeguard_aidge_v2: pipeline finished $(date +%H:%M) (written by tools/aidge/after_v2_pipeline.sh)"
  if ! grep -q "PIPELINE DONE" $W/pipeline.log; then
    echo "**The pipeline stopped early.** Last steps:"
    echo '```'; grep -a "STEP\|Error\|error\|Traceback" $W/pipeline.log | tail -8; echo '```'
  fi
  echo "Epochs (board val F1@0.5 / false boxes per board image / all-val F1):"
  echo '```'
  python3 -c "
import json
for l in open('$HOME/edgeguard_data/runs/aidge_v2_float/board_f1.jsonl'):
    d=json.loads(l); print('epoch %2d  board %.3f  fp/img %.3f  all %.3f %s' % (d['epoch'], d['board']['f1'], d['board']['fp_per_image'], d['all']['f1'], '<- best so far' if d.get('best') else ''))"
  echo '```'
  if [ -f models/edgeguard_aidge_v2_eval.json ]; then
    echo "Same 560 val images (eval_raw.py table: F1@0.4 P/R, F1@0.5 P/R, false boxes per image):"
    echo '```'
    grep -a -E "^(model|aidge|v2_uint8)" $W/pipeline.log | tail -30
    echo '```'
  fi
  echo "Compiler: $(grep -a -E 'bytes|cycles|uJ' models/edgeguard_aidge_v2_nnpa_compiler.txt 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g; s/\*\*\* INFO: //' | tr '\n' ' ')"
  echo "Official: $(grep -a -E 'scaling_din|bytes|cycles|uJ' models/edgeguard_aidge_v2_official_export_log.txt 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g; s/\*\*\* INFO: //' | tr '\n' ' ')"
} > $OUT

if [ -f model_params_aidge_v2.h ]; then
  b(){ name=$1; shift; make clean >/dev/null 2>&1; nice make all board=EVBTINY "$@" > bin/lp/build_$name.log 2>&1 || { echo "- $name: BUILD FAILED (bin/lp/build_$name.log)" >> $OUT; return 1; }
    cp build/edgeguard_flash_copy.bin bin/lp/edgeguard_$name.bin
    echo "- \`bin/lp/edgeguard_$name.bin\` md5 $(md5sum bin/lp/edgeguard_$name.bin | cut -c1-8), warnings $(grep -c -i warning bin/lp/build_$name.log)" >> $OUT; }
  echo "Firmware built for aidge_v2:" >> $OUT
  b lp5_fast_aidge_v2 lp=5 fast=1 model_params=model_params_aidge_v2.h
  b lp5_fast_aidge_v2_uart lp=5 fast=1 lp_uart=1 model_params=model_params_aidge_v2.h
  b calib_aidge_v2 mode=calibrate model_params=model_params_aidge_v2.h
  if [ -f model_params_aidge_v2_official.h ]; then
    b lp5_fast_aidge_v2_official_uart lp=5 fast=1 lp_uart=1 input_rescale=1 model_params=model_params_aidge_v2_official.h
    b calib_aidge_v2_official mode=calibrate input_rescale=1 model_params=model_params_aidge_v2_official.h
  fi
  echo "Models: \`models/edgeguard_aidge_v2_uint8_qdq.onnx.nnpa\` md5 $(md5sum models/edgeguard_aidge_v2_uint8_qdq.onnx.nnpa 2>/dev/null | cut -c1-8), \`models/edgeguard_aidge_v2_official_int8.nnpa\` md5 $(md5sum models/edgeguard_aidge_v2_official_int8.nnpa 2>/dev/null | cut -c1-8)" >> $OUT
  cat >> $OUT <<'EOS'
Flash aidge_v2 only if its board F1 beats aidge_v1 (0.672 uint8 / 0.675 float) above. Board powered, J1 in, no battery:
```bash
F="sudo $HOME/colibry-flash-env/bin/python $HOME/colibryNPU_SDK/riscv_runtime/tools/bin_loader/colibry-flashtool.py"
$F models/edgeguard_aidge_v2_uint8_qdq.onnx.nnpa 0x20000 -i spi && $F bin/lp/edgeguard_calib_aidge_v2.bin 0x0 -i spi
```
EOS
fi
{ echo; cat $OUT; echo; echo '---'; } >> ~/claude_bridge/history.md
cat $OUT >> ~/claude_bridge/latest.md
echo AFTER DONE
