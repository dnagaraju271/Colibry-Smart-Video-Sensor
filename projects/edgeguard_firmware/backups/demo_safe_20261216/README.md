# Demo-safe backup, 2026-12-16

Known-good state before the lp5_fast / AIDGE work:
- `edgeguard_lp5.bin`: lp=5 firmware (BLE counts, 30 s heartbeat, VBAT), built for model edgeguard_v2_uint8.
- `edgeguard_v2_uint8.tflite.nnpa`: the model currently in flash at 0x20000 (18,112 bytes = model_size 1132 words in the boot log).
- `edgeguard_v2_uint8.tflite`: its source model.
- `model_params.h`: the matching post-processing parameters (out scale 0.102912106, zero point 177, HWC_PAD8).

Check the files first: `md5sum -c MD5SUMS` (from this folder).

## Restore
Run in the ssh window (needs sudo). J1 removed, battery connected, S1 ON.

Firmware at 0x0:

    cd ~/Colibry-Smart-Video-Sensor/projects/edgeguard_firmware
    sudo ~/colibry-flash-env/bin/python ~/colibryNPU_SDK/riscv_runtime/tools/bin_loader/colibry-flashtool.py backups/demo_safe_20261216/edgeguard_lp5.bin 0x0 -i spi

Model at 0x20000 (only if the model was changed):

    sudo ~/colibry-flash-env/bin/python ~/colibryNPU_SDK/riscv_runtime/tools/bin_loader/colibry-flashtool.py backups/demo_safe_20261216/edgeguard_v2_uint8.tflite.nnpa 0x20000 -i spi

Source: `cp backups/demo_safe_20261216/model_params.h model_params.h`. Rebuild any firmware only after that, so it matches the v2 model.
Then turn S1 OFF and back ON. The boot log or receiver should show model edgeguard_v2_uint8.
