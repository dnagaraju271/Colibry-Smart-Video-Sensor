# EdgeGuard stage C – results (2026-12-07)

Stage C is committed and pushed (`0db40cc`), and the low-power build works on
the board. The current figures are still estimates: the PPK2 measurement is
still to run, with the procedure below (also in [POWER.md](POWER.md)).

**STATUS:** stage B is noted as verified (in 3 / out 2) in
`docs/STATUS_2026-12-07.md`, now the newest STATUS file.

**Low-power mode:** `make all lp=N` adds one change per step, so the PPK2 can
measure each on its own. `tools/build_lp.sh` builds all of them into
`bin/lp/`, and `lp=5` is the full low-power build.

| lp | Adds | Est. power |
|---|---|---|
| 0 | Bench firmware, 8 fps | 1.33 mW |
| 1 | No UART prints, no LED | 1.23 mW |
| 2 | No preview buffer or PC link, 17 of 32 SRAM blocks on (was 23) | 1.23 mW (saves little at 8 fps: the chip never sleeps) |
| 3 | CPU halted at a slow clock while the frame is read out | 0.96 mW |
| 4 | 1 fps when nobody is in view, 4 fps when someone is | 0.32 mW idle / 0.60 mW active |
| 5 | BLE sent in 2 s bursts, 30 s heartbeat | **0.19 mW idle** (≈57 µA at 3.3 V) |

Deep sleep between frames was already in every build. The estimates use the
measured times per frame (readout 69 ms, inference 32 ms, post-processing
5.7 ms). The sleep current, the readout current and the camera are
assumptions (the camera uses a sibling sensor's figures), so they rest on the
PPK2 numbers. The full model and its parameters are in [POWER.md](POWER.md).

**Board check of lp=5 (with the UART log on):**
- The frame rate went from 1 to 4 fps when the walker came in.
- The crossing was counted and its BLE message went out in the same frame.
- It went back to 1 fps when the room was empty.
- Heartbeats came every 30 s, and advertising stopped 2 s after each message.

**Things found and fixed (they affect every build):**
- **RTC timer stopped:** the vendor's interrupt handler never cleared its
  flag, so the timer froze after a few minutes. That also disabled stage A's
  sleep safety net. It's now steady on the board.
- **RTC clock runs at half speed:** 16384 Hz, not the 32768 Hz the SDK
  assumes, so every RTC time was 2× too long. Corrected.
- **Receiver README was wrong:** the nRF always advertises every 300 ms. The
  README is fixed.

**Limitations:**
- The advertising interval can only be changed by reflashing the nRF, which
  is why lp=5 uses bursts instead.
- At 1 fps idle, a fast walker can first be seen already past the line, so
  check counting with a walk test on lp=5.
- The two counting misses from stage A happened again: right→left walkers
  seen too late, and a close walker read as a light change.

**For the Mac:** run the receiver with `--heartbeat 30` when lp=5 is on the
board. The bench firmware (lp=0) is back on the board.

Sources:
- [PAG7920LT (EPS Global)](https://www.epsglobal.com/products/semiconductors/sensing-and-haptics/cmos-image-sensors/pag7920lt)
- [PAG7830LT power figures (EPS Global)](https://www.epsglobal.com/products/semiconductors/sensing-and-haptics/cmos-image-sensors/pag7830lt)

## PPK2 measurement procedure (board alone, from flash)

**Prepare** (USB and probe connected, as usual):
1. Build every step: `tools/build_lp.sh`. Leave the model in flash at
   0x20000 (it does not change).
2. Flash the step to measure:
   `~/colibry-flash-env/bin/python ~/colibryNPU_SDK/riscv_runtime/tools/bin_loader/colibry-flashtool.py bin/lp/edgeguard_lpN.bin 0x0 -i spi`
3. Stop every PC tool that uses the FTDI (live_web.py, uart_log.py), stopping
   each by its own PID.

**Connect:**
4. Power the board off (PWR_OFF; it toggles, so check the board is really
   off: no LED, no current).
5. **Unplug the USB cable** (the FTDI and its USB supply would back-power the
   board and add mA). **Unplug the debug probe** (and set the probe switch
   away from JTAG), so the board runs only from its own flash.
6. PPK2 in **Source Meter** mode. Set the voltage to the board's battery
   input (check the EVBTINY schematic for the VBAT/VIN header that bypasses
   USB, typically 3.0–3.3 V). VOUT goes to that pin, GND to GND.
   Alternative: **Ampere Meter** mode in series with the board's own supply.
7. Power on from the PPK2 (and press PWR_OFF once if the board needs it to
   start). Run the Mac receiver to confirm the firmware runs without UART:
   `python3 edgeguard_ble_web.py` for lp=0..4, `--heartbeat 30` for lp=5.
   The page shows "receiving".

**Record** (nRF Connect Power Profiler, 100 kS/s):
8. Wait 15 s: the background learns (≈6 s), then lp≥4 drops to 1 fps.
9. **Idle:** room empty, 120 s window (four lp=5 heartbeats). Note the
   average current.
10. **Active:** someone walks back and forth across the line for 60 s. Note
    the average and the crossings on the receiver page.
11. **One frame:** zoom on one frame and note:
    - the sleep floor (I_sleep)
    - the readout plateau (≈69 ms; I_read)
    - the inference block (32 ms; I_inf)
    - the post-processing tail (6 ms; I_cpu)
    - for lp=5: one advertising burst (2 s, 7 events) and the nRF floor
      between bursts

    These four currents replace the assumptions above. Re-run the model with
    them and compare with steps 9–10.
12. Repeat 2–11 for each lp step. For lp=0 the room-empty number still
    includes the 8 fps pipeline. Do not connect live_web.py: SPIS reads add
    current.

**Fill in:**

| lp | Idle avg (mA) | Active avg (mA) | Sleep floor | Readout | Inference | Notes |
|---|---|---|---|---|---|---|
| 0 | | | | | | |
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |
| 4 | | | | | | |
| 5 | | | | | | |

**Optional experiments** (one change at a time, measured against lp=5):
- `EG_HFCLK_FREQUENCY_MHZ 20`: longer inference, lower peak
- `EG_LP_IDLE_FPS 2`: better first-detection latency, higher idle power
- `EG_LP_BLE_BURST_MS 1000` and a 60 s heartbeat

**Afterwards:** USB and probe back, flash `bin/lp/edgeguard_lp0.bin` for bench
work.

**Known risk of idle 1 fps:** a fast walker can be first seen already past
the line. The right→left side-confirm issue from stage A is worse at 1 fps,
so check counting with walk tests on lp=5 before using it in the field.
