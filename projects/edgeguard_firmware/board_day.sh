#!/usr/bin/env bash
# EdgeGuard board day: run INSIDE the VM, in a terminal you can type into
# (for example `ssh -t nagaraju@192.168.64.3` from the Mac, then):
#     bash ~/Colibry-Smart-Video-Sensor/projects/edgeguard_firmware/board_day.sh
#
# Every step asks first: Enter = run, s = skip, q = quit. Logs go to board_day_logs/.
# sudo is used for FTDI access, as in your earlier sessions; type the password yourself.
#
# Before starting:
#   1. Plug the ColibryProbe + EvalboardTiny into the Mac with USB-C.
#   2. In the UTM window: USB icon in the toolbar -> select the FTDI device, so the VM owns it.
#   3. Probe switch on JTAG. If anything hangs: "Wait Start" reset (hold PWR_OFF, hold the
#      board's User button, release PWR_OFF, release User button) and run the step again.

FW="$(cd "$(dirname "$0")" && pwd)"
SDK="${COLIBRY_SDK_PATH:-$HOME/colibryNPU_SDK}"
FLASHPY="$HOME/colibry-flash-env/bin/python"
CNNPY="$HOME/colibry-cnn-env/bin/python"
TOOLS="$SDK/riscv_runtime/tools/bin_loader"
JTAG="${EG_JTAG_URL:-ftdi://ftdi:4232hp:5:2/1}"
UART="${EG_UART:-/dev/ttyUSB2}"
MODEL="$FW/models/edgeguard_v2_uint8.tflite"
NNPA="$MODEL.nnpa"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$FW/board_day_logs/$STAMP"
mkdir -p "$LOG"
cd "$FW" || exit 1

ask() {  # ask "title"  -> returns 0 to run, 1 to skip
  echo; echo "=================================================================="
  echo " $1"; echo "=================================================================="
  read -r -p "Enter = run, s = skip, q = quit: " a
  [ "$a" = "q" ] && { sudo chown -R "$USER:$USER" "$LOG" "$HOME/edgeguard_data/board_frames" "$HOME/flash_backups" 2>/dev/null; echo "Stopped. Logs: $LOG"; exit 0; }
  [ "$a" = "s" ] && return 1
  return 0
}
uart_start() {  # uart_start file  (your user is in the dialout group: no sudo needed)
  stty -F "$UART" 115200 raw -echo -ixon -ixoff cs8 -cstopb -parenb
  cat "$UART" > "$1" & UART_PID=$!
  sleep 1
}
uart_stop() { kill "$UART_PID" 2>/dev/null; wait "$UART_PID" 2>/dev/null; }
load_sram() {  # load_sram file.bin
  sudo "$FLASHPY" "$TOOLS/colibry-sramtool.py" "$1" 0x10000000 --run -p "$JTAG"
}

# ------------------------------------------------------------------ 0
if ask "0. Check: board visible to the VM, files present"; then
  lsusb | grep -i -E "0403|ftdi" || echo "!! No FTDI device. In UTM: USB icon -> select the FTDI/ColibryProbe device."
  ls -l /dev/ttyUSB* 2>/dev/null || echo "!! No /dev/ttyUSB* (UART). Same fix as above."
  for f in "$NNPA" bin/stream/edgeguard.bin bin/calibrate/edgeguard.bin bin/run/edgeguard.bin; do
    [ -f "$f" ] && echo "ok   $f" || echo "!! missing $f (run vm_build.sh from the Mac first)"
  done
  # Read-only flash check: reads the flash ID and stops ("Nothing done").
  # Never use the SDK's --check_only: it ERASES flash sector 0x00000 and writes a test pattern.
  sudo "$FLASHPY" "$TOOLS/colibry-flashtool.py" -i spi 2>&1 | grep -E "Flash ID|ERROR|Nothing done" | head -3
fi

# ------------------------------------------------------------------ 1
if ask "1. BACK UP flash 0x00000 (firmware) and 0x20000 (model) - read only"; then
  mkdir -p "$HOME/flash_backups"
  for a in 0x00000 0x20000; do
    sudo "$FLASHPY" "$HOME/Colibry-Smart-Video-Sensor/scripts/board/read_flash_sector_jtag_cache_safe.py" \
      --sdk-root "$SDK" --address $a --size 0x10000 --port "$JTAG" \
      --output "$HOME/flash_backups/flash_${a}_64k_$STAMP.bin" 2>&1 | tail -4
  done
  ls -la "$HOME/flash_backups" | tail -4
  echo "Restore later with: sudo $FLASHPY $TOOLS/colibry-flashtool.py <backup.bin> <address> -i spi"
fi

# ------------------------------------------------------------------ 2
if ask "2. WRITE the EdgeGuard model to flash at 0x20000 ($(basename "$NNPA"), $(stat -c %s "$NNPA" 2>/dev/null) bytes)"; then
  echo "This overwrites the model area of the flash. Step 1 made the backup."
  read -r -p "Type YES to write: " ok
  if [ "${ok^^}" = "YES" ]; then
    sudo "$FLASHPY" "$TOOLS/colibry-flashtool.py" "$NNPA" 0x20000 -i spi 2>&1 | tail -5
  else
    echo "Not written."
  fi
fi

# ------------------------------------------------------------------ 3
if ask "3. CAMERA: run stream firmware from SRAM and save 20 frames as PNG"; then
  uart_start "$LOG/uart_stream.log"
  load_sram bin/stream/edgeguard.bin
  sleep 3
  echo "--- UART (boot):"; cat "$LOG/uart_stream.log"
  sudo "$FLASHPY" tools/capture_frames.py --sdk "$SDK" --out "$LOG/frames_test" --count 20
  uart_stop
  echo "Open the PNGs in $LOG/frames_test (on the Mac: copy with scp). Do they show the scene?"
fi

# ------------------------------------------------------------------ 4
if ask "4. DATASET: capture more frames (people walking past) - Ctrl+C to stop"; then
  read -r -p "How many frames (e.g. 300)? " n; n=${n:-300}
  uart_start "$LOG/uart_capture.log"
  load_sram bin/stream/edgeguard.bin
  sleep 3
  sudo "$FLASHPY" tools/capture_frames.py --sdk "$SDK" --out "$HOME/edgeguard_data/board_frames/$STAMP" --count "$n" --every 2
  uart_stop
fi

# ------------------------------------------------------------------ 5
if ask "5. PROOF: one-frame inference on the NNPA, compared with TFLite on the PC"; then
  uart_start "$LOG/uart_calib.log"
  load_sram bin/calibrate/edgeguard.bin
  echo "Waiting for the dump (about 15 s at 115200 baud) ..."
  for _ in $(seq 1 40); do grep -q EG_CALIBRATION_DONE "$LOG/uart_calib.log" && break; sleep 1; done
  uart_stop
  "$CNNPY" tools/calibrate_ofmap_layout.py "$LOG/uart_calib.log" "$MODEL" --save-frame "$LOG/calib_frame.png" 2>&1 | grep -v -i "cuda\|oneDNN\|tensorflow/\|E0000\|W0000"
  echo "If it says MATCH with a layout other than HWC:"
  echo "  $CNNPY tools/gen_model_params.py $MODEL --layout <LAYOUT>   then re-run vm_build.sh"
fi

# ------------------------------------------------------------------ 6
if ask "6. COUNTING: run the full pipeline and watch UART (walk across the camera)"; then
  read -r -p "Seconds to watch (e.g. 60)? " secs; secs=${secs:-60}
  uart_start "$LOG/uart_run.log"
  load_sram bin/run/edgeguard.bin
  echo "Watching for $secs s; the USER LED blinks on each counted crossing ..."
  timeout "$secs" tail -f "$LOG/uart_run.log" | grep --line-buffered -E "^F |CROSSING|WARNING|ERROR|EdgeGuard|model="
  uart_stop
  echo "Totals:"; grep "^F " "$LOG/uart_run.log" | tail -1
  echo "Bluetooth: on the Mac run  python3 tools/ble_receiver.py  (pip install bleak)"
fi

sudo chown -R "$USER:$USER" "$LOG" "$HOME/edgeguard_data/board_frames" "$HOME/flash_backups" 2>/dev/null
echo; echo "Done. Logs in $LOG"
