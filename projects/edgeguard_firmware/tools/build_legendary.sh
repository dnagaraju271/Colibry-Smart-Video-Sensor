#!/usr/bin/env bash
# Legendary attempt builds (2026-12-20): BLE-only, idle 5 fps, camera exposure cap,
# board-calibrated model, FPS report over BLE. Builds only: nothing is flashed.
# See docs/LEGENDARY_TEST.md.
#
#   tools/build_legendary.sh
#
# Writes bin/lp/edgeguard_<name>.bin (+ build_<name>.log) and prints the md5s.
set -euo pipefail
cd "$(dirname "$0")/.."

MP=model_params_aidge_v2_board128.h
NNPA=models/edgeguard_aidge_v2_board128_int8.nnpa
want=$(sed -n 's/^#define EG_MODEL_NNPA_MD5 *"\([0-9a-f]*\)".*/\1/p' "$MP")
got=$(md5sum "$NNPA" | cut -d' ' -f1)
[ "$want" = "$got" ] || { echo "model check FAILED: $MP wants $want, $NNPA is $got"; exit 1; }

# Thresholds unchanged (app_config.h: 0.50 active, 0.40 idle / fast-wake window).
COMMON="board=EVBTINY lp=5 fast=1 input_rescale=1 ble=cont ble_fps=1 idle_fps=5 expo_cap_us=16000 model_params=$MP"

build() {
  local name=$1; shift
  make clean >/dev/null
  make all $COMMON "$@" > "bin/lp/build_$name.log" 2>&1 || { tail -20 "bin/lp/build_$name.log"; exit 1; }
  cp build/edgeguard_flash_copy.bin "bin/lp/edgeguard_$name.bin"
}

build lp5_cont_f15_idle5_expo16_aidge_v2_board128       active_fps=15   # A: power < 2 mW attempt
build lp5_cont_f16_idle5_expo16_aidge_v2_board128       active_fps=16   # B: FPS > 15 attempt
build lp5_cont_f15_idle5_expo16_aidge_v2_board128_uart  active_fps=15 lp_uart=1   # A + UART log (EG_EXPO lines)
build lp5_cont_f16_idle5_expo16_aidge_v2_board128_uart  active_fps=16 lp_uart=1   # B + UART log
make clean >/dev/null

md5sum "$NNPA" bin/lp/edgeguard_lp5_cont_f1[56]_idle5_expo16_aidge_v2_board128*.bin
