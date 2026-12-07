# EdgeGuard low power (stage C) – 2026-12-07

## Builds

`make all board=EVBTINY lp=N` (N = 0..5, cumulative) or `tools/build_lp.sh`
(clean build of every step → `bin/lp/edgeguard_lp<N>.bin`; the SDK does not
rebuild when only CFLAGS change). `lp=5` is the full EG_LOW_POWER build.
`tools/build_lp.sh 5 uart` → `edgeguard_lp5_uart.bin` with the UART log (bench
check only, never for current measurements).

| lp | Adds | Code / bss | SRAM cuts on |
|---|---|---|---|
| 0 | Bench firmware: UART log, PC preview, 8 fps, BLE advertising every 300 ms | 53.9 k / 37.2 k | 23 / 32 |
| 1 | printf compiled out (`uart_printf=0`, UART clock off), no crossing LED | 49.7 k / 37.3 k | 22 |
| 2 | No PC link: SPIS DMA off, no preview buffer (19.2 kB), no PC commands, no frame statistics; RTC tick 1 s | 49.0 k / 14.6 k | 16 |
| 3 | Frame readout waited for in `LOW_POWER_CLOCK_SLOW_MODE` (CPU halted, PLL slowed, as in the vendor example) instead of a 1 ms polling loop | 49.2 k / 18.6 k | 17 |
| 4 | Adaptive frame rate: 1 fps idle, 4 fps from the first detection (after the background gate) or live non-static track, back to 1 fps after 3 s with nothing; 4 fps until the background is learned | 49.7 k / 18.1 k | 17 |
| 5 | BLE in bursts: advertise 2 s after each message, then `ADV_STOP`; heartbeat 30 s (Mac receiver: `--heartbeat 30`) | 49.8 k / 17.9 k | 17 |

Present in every build, lp=0 included: deep sleep between frames (PLL off,
NNPA data buffers shut down by the SDK), sleep during inference, VDD 0.8 V
(the minimum in the product spec) at 40 MHz.
SPIS and DBGM clocks stay on in every build, as in the vendor examples
(debug/flash access). They are gated with everything else during sleep.

Not changed:
- **nRF advertising interval.** The nRF app always advertises at 300 ms:
  `ADV_INTERVAL_MS_NORMAL` (1.8 s) is never used, and no SPI opcode sets the
  interval. Bursts are the only lever without reflashing the nRF.
- **HFCLK.** At 20 MHz the inference would take about 64 ms instead of 32 ms
  with similar dynamic energy, plus more leakage time. This is a PPK2
  experiment, not a default change.

## Fixes found on the bench (all builds)

- **RTC ticks stopped.** The SDK's RTC handler never clears
  `RTC_INT_STATUS`, so the tick counter froze after some minutes (`rtc=`
  stuck at 34 in walk session `20261207_board_A`, at 96 in the stage B log).
  That also disabled stage A's sleep backstop. `main.c` now has its own
  handler (clear, count, reload), plus a once-per-frame poll that recovers a
  compare event lost while another interrupt was being serviced.
- **The RTC runs at 16384 Hz, not 32768.** The nRF's LF clock output
  toggles a pin on each 32 kHz tick, so the frequency is halved. The SDK's
  RTC times were 2× too long (250 ms ticks were really 500 ms).
  `EG_LF_HZ 16384` corrects our own uses. Measured: 166.4 k counts in 10.15 s.

Bench result, lp=5 with the UART log (2026-12-07, room empty, then one walk):
- ticks every 1.0 s
- heartbeat every 30.5 s
- advertising off 1.5–2 s after each message
- 1 → 4 fps on the first detection
- crossing counted (in=1), and a `C` message sent in the same frame
- back to 1 fps when the room was empty again
- 0 skipped frames, 0 late frames

lp=0 after the fix: ticks every 0.250 s, 7.88 fps, 0 skipped frames,
heartbeat every 10.1 s.

## Measured per-frame timing (lp=5, RTC at 16384 Hz)

| Phase | Time per frame |
|---|---|
| Readout wait: wake on the exposure pin → frame in NNPA memory | 69.1 ms |
| Inference (NNPA, CPU in `LOW_POWER_INFERENCE_MODE`) | 32.2 ms |
| Post-processing: detect, gate, track, background update | 5.7 ms |
| UART log in lp=0 (≈195 chars/frame at 115200 with 2 gated boxes, busy-wait flush) | ≈17 ms (estimate) |

At 8 fps (125 ms per frame) the chip is awake 107–124 ms of each frame, so
deep sleep hardly happens. The frame rate is the main lever.

## Estimated average power per step

Model per frame:
`(readout × I_read + inference × 2.1 mA + (post + UART) × I_cpu + sleep × I_sleep) / period`.

| Parameter | Value | Source |
|---|---|---|
| I_inf | 2.1 mA at 0.8 V, 40 MHz | Product spec: "2.1 mA continuous inferences" |
| I_cpu | 1.0 mA (CPU 40 MHz × 20 µA/MHz = 0.8 mA, + 0.2 mA peripherals/SRAM) | Spec + **assumption** |
| I_read in slow mode | 0.4 mA | **Assumption** |
| I_sleep | 50 µA at 23 SRAM cuts, −1 µA per cut powered off | **Assumption** |
| Camera | 0.015 + 0.0144 × fps mW | Fit to the PAG7830LT, a sibling sensor (no PAG7920LT figure is published) |
| nRF advertising every 300 ms | +50 µA | Vendor note in the nRF app |
| nRF LF clock output (GPIOTE channel) | ~10 µA | Vendor note in the nRF app |
| nRF base | ~3 µA | **Assumption** |

Rail voltages used: Colibry core 0.8 V, camera 1.8 V, nRF 3.0 V.
"Input @3.3 V" is the total power divided by 3.3 V with ideal regulators.
Regulator losses, board LEDs and leakage are **not** included: that is what
the PPK2 is for.

| Step | Colibry core | Camera | nRF | Total | Input @3.3 V |
|---|---|---|---|---|---|
| 0 bench, 8 fps | 1276 µA (1021 µW) | 130 µW | 180 µW | **1331 µW** | ≈403 µA |
| 1 no UART / LED | 1146 µA (917 µW) | 130 µW | 180 µW | **1227 µW** | ≈372 µA |
| 2 no PC link, SRAM 17 cuts, 1 s tick | 1146 µA (917 µW) | 130 µW | 180 µW | **1227 µW** | ≈372 µA |
| 3 slow-clock readout | 814 µA (651 µW) | 130 µW | 180 µW | **961 µW** | ≈291 µA |
| 4 idle (1 fps) | 140 µA (112 µW) | 29 µW | 180 µW | **321 µW** | ≈97 µA |
| 4 active (4 fps) | 429 µA (343 µW) | 72 µW | 180 µW | **595 µW** | ≈180 µA |
| 5 idle, BLE bursts | 140 µA (112 µW) | 29 µW | 48 µW | **189 µW** | ≈57 µA |
| 5, someone in view 5 % of the time, 20 crossings/h | | | | **≈206 µW** | ≈62 µA |

Notes:
- **Step 2.** It saves almost nothing at 8 fps, because the chip never
  sleeps. Its SRAM saving (6 cuts) only counts once there is sleep time
  (steps 4–5). It matters for the next steps, not on its own.
- **Inference.** It is the largest share per frame: 68 µC, against 28 µC for
  the slow-mode readout and 6 µC for post-processing. Fewer frames (step 4)
  saves the most.
- **At lp=5 idle, the floor is the sleep current.** Fifty of the
  112 µW Colibry figure is assumed sleep power, and the nRF's LF clock output
  (≈30 µW) needed for the RTC is the largest nRF item. Both need measuring.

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
