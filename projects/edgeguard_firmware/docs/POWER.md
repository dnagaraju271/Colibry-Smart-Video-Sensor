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

**lp=5 fast variant** (`make all board=EVBTINY lp=5 fast=1` → `bin/lp/edgeguard_lp5_fast.bin`,
2026-12-16). lp=5 missed most walks. In the bench log the first frame after the
1 → 4 fps switch came 1.0 s after the waking detection, because the camera
finishes its current frame period first. The fast variant idles at 3 fps,
runs 6 fps when active, and tracks in a relaxed mode while idle and for 3 s
after a wake: score 0.40, side confirmed by 1 frame, travel 20 px, match
distance 45 px. Estimated ≈389 µW (≈118 µA) against ≈207 µW for lp=5, with
someone in view 5 % of the time. `idle_fps=2` → ≈303 µW (≈92 µA). Not measured yet.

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

## PPK2 measurement procedure

From the EvalboardTiny user manual (`ColibryNPU_EvaluationKit_UM.pdf`,
§4.2.2, 4.2.12, 4.2.15, 4.3.3, 4.3.5):
- **Supply:** the board runs from EXT_VBAT (min 2.0 V), selected with
  slider S1.
- **Sources:** EXT_VBAT comes from the probe's 3.3 V through the VBAT
  jumper **J1**, from a CR927 coin cell in holder **BT1**, or from a LiPo on
  **J6** (JST ZH 1.5 mm).
- **J1 for measurement:** "for power measurement an ammeter can be
  connected to J1 instead of the jumper".
- **PWR_OFF:** the probe's power button cuts the probe's 3.3 V.
- **Battery use:** remove J1 when running on a battery.

### Method A (main): PPK2 Ampere Meter in series on J1, probe connected

This measures the whole board as supplied through EXT_VBAT at 3.3 V, so the
"Input @3.3 V" column above applies directly. PWR_OFF still works.
The probe's USB link stays up, so you can flash between steps without
recabling.

**Prepare:**
1. Build every step: `tools/build_lp.sh`. Leave the model in flash at
   0x20000 (it does not change).
2. Flash the step to measure:
   `~/colibry-flash-env/bin/python ~/colibryNPU_SDK/riscv_runtime/tools/bin_loader/colibry-flashtool.py bin/lp/edgeguard_lpN.bin 0x0 -i spi`
3. Stop every PC tool that uses the FTDI (live_web.py, uart_log.py), stopping
   each by its own PID. A running tool keeps driving the UART and SPI lines
   (see leakage below), and SPIS reads add current.

**Connect:**
4. Press PWR_OFF until the board is off (it toggles: no LED; the receiver
   page goes stale).
5. Remove jumper **J1**. **No battery in BT1, nothing on J6.**
6. PPK2 in **Ampere Meter** mode, its own USB connected for power and data.
   - **VIN** goes to the J1 pin on the **probe's 3.3 V side**.
   - **VOUT** goes to the J1 pin on the **board's EXT_VBAT side** (check the
     silkscreen or schematic).
   - **GND** goes to board GND (the PPK2 needs it as reference).
   - Leave S1 where the manual sets it for EXT_VBAT.
7. Enable the PPK2 power output (in Ampere Meter mode the current passes
   through it). Press PWR_OFF once to power the board.
8. Check the firmware runs without the UART: on the Mac,
   `python3 edgeguard_ble_web.py` (lp=0..4) or `--heartbeat 30` (lp=5).
   The page shows "receiving".

**Leakage through the probe's signal lines.** With the probe connected, its
UART, SPI and JTAG lines stay wired to the board. A line the FTDI drives
high (UART TX idles high) can feed the board through the chip's I/O
protection diodes. That current bypasses J1, so the PPK2 reads **too low**.
A line held low against a board pull-up adds current that **does** pass
J1 (reads too high). Check it once, before the series:
- **Back-feed test:** J1 open, nothing on VIN, probe connected, PC tools
  stopped. Measure EXT_VBAT to GND with a multimeter. It must be about 0 V.
  A few hundred mV or more means the probe is feeding the board through
  its signal lines, and the board LED may glow faintly.
- **Cross-check:** measure one build (lp=5 idle) with method A and again
  with method B (no probe). Different averages mean probe leakage. Correct
  the method-A results by that offset, or use method B for the final
  numbers.
- **Probe switch:** if the probe has the JTAG/SPI selector, try both
  positions; keep the one with less difference.

### Method B (alternative): battery only, probe disconnected

The board runs exactly as in the field: no probe lines, no leakage, battery
voltage instead of 3.3 V.
1. Flash the step as in method A (steps 1–3), then power off and **unplug
   the probe**.
2. **Remove J1.** No coin cell in BT1.
3. PPK2 in **Source Meter** mode at the battery voltage to emulate:
   3.0 V for a CR927, 3.7 V for a LiPo (do not go below EXT_VBAT min
   2.0 V). VOUT goes to **J6 +**, GND to **J6 −**, through a JST ZH 1.5 mm
   lead. **Check the polarity on the board before connecting.**
4. Enable the output. The board starts without PWR_OFF (that button is on the
   probe). Check on the Mac page as in step 8.

### Record (nRF Connect Power Profiler, 100 kS/s, both methods)

9. Wait 15 s: the background learns (≈6 s), then lp≥4 drops to 1 fps.
10. **Idle:** room empty, 120 s window (four lp=5 heartbeats). Note the
    average current.
11. **Active:** someone walks back and forth across the line for 60 s. Note
    the average and the crossings on the receiver page.
12. **One frame:** zoom on one frame and note:
    - the sleep floor (I_sleep)
    - the readout plateau (≈69 ms; I_read)
    - the inference block (32 ms; I_inf)
    - the post-processing tail (6 ms; I_cpu)
    - for lp=5: one advertising burst (2 s, 7 events) and the nRF floor
      between bursts

    These four currents replace the assumptions above. Re-run the model with
    them and compare with steps 10–11.
13. Repeat for each lp step. Method A only needs step 2 and a PWR_OFF press
    between steps.

**Afterwards:** put J1 back (method A) or reconnect the probe and put J1 back
(method B). Flash `bin/lp/edgeguard_lp0.bin` for bench work.

**Fill in:**

| lp | Method | Idle avg (mA) | Active avg (mA) | Sleep floor | Readout | Inference | Notes |
|---|---|---|---|---|---|---|
| 0 | A | | | | | | |
| 1 | A | | | | | | |
| 2 | A | | | | | | |
| 3 | A | | | | | | |
| 4 | A | | | | | | |
| 5 | A | | | | | | |
| 5 | B (3.0 V) | | | | | | |

**Optional experiments** (one change at a time, measured against lp=5):
- `EG_HFCLK_FREQUENCY_MHZ 20`: longer inference, lower peak
- `EG_LP_IDLE_FPS 2`: better first-detection latency, higher idle power
- `EG_LP_BLE_BURST_MS 1000` and a 60 s heartbeat

**Known risk of idle 1 fps:** a fast walker can be first seen already past
the line. The right→left side-confirm issue from stage A is worse at 1 fps,
so check counting with walk tests on lp=5 before using it in the field.

## AIDGE v1 builds: idle current per frame and per inference (sheet, 2026-12-16)

Model `edgeguard_aidge_v1` (`docs/AIDGE_PIPELINE.md`) at 0x20000 (flashed 2026-12-17;
board timing: inference 32.3–33.9 ms, readout 69.1 ms, post 5.2–7.2 ms). **Not measured yet.** Its export
estimate: **1,269,976 cycles, 68.7 µJ per inference** (nnpa-compiler, core 0.8 V,
regulator not included). All builds use `model_params=model_params_aidge_v1.h`.

| Build | File | Idle rate | What runs per frame |
|---|---|---|---|
| lp5 | `bin/lp/edgeguard_lp5_aidge_v1.bin` | 1 fps | readout + inference + post |
| lp5_fast | `bin/lp/edgeguard_lp5_fast_aidge_v1.bin` | 3 fps | readout + inference + post |
| lp5_fast_noinfer | `bin/lp/edgeguard_lp5_fast_aidge_v1_noinfer.bin` (`noinfer=1`) | 3 fps, fixed | readout only, no NNPA, no post (no counting; BLE heartbeats still sent) |

Measure each the same way (method B above, or the LiPo on J6 with the PPK2 in
series). Room empty, after the first 15 s, 120 s window (four heartbeats).
Record V the same way for all three.

| Build | V (V) | I_idle avg (µA) | P = V·I (µW) | Sleep floor I_floor (µA) | Inference block: ΔI (mA) × t (ms) | Notes |
|---|---|---|---|---|---|---|
| lp5 | | | | | | |
| lp5_fast | | | | | | |
| lp5_fast_noinfer | | | | | – | |

**Formulas** (f = idle rate: 1 fps for lp5, 3 fps for the fast builds):
- Energy per frame, battery side: `E_frame = (P − V·I_floor) / f`.
  - lp5 and lp5_fast should give the same E_frame (same frame work, different rate).
- Inference + post-processing per frame, battery side:
  `E_inf_batt = (P_lp5_fast − P_lp5_fast_noinfer) / 3`.
  - Cross-check from the PPK2 zoom: `E_inf_zoom = V · ΔI · t` over the 32 ms block (ΔI above I_floor).
- Compare with the export: `E_inf_core = η · E_inf_batt − E_post`.
  - η: buck efficiency at this load, from the TPS6286x datasheet curve at the measured V.
  - `E_post ≈ 6 ms × 1.0 mA × 0.8 V ≈ 4.8 µJ` (assumed CPU current, table above).
  - Ratio `E_inf_core / 68.7 µJ`. About 1 means the export's estimate holds.
- Readout + sleep cost per second: `P_lp5_fast_noinfer`. The share of inference in
  lp5_fast is `(P_lp5_fast − P_lp5_fast_noinfer) / P_lp5_fast`.
- Battery life at idle: `t = C_mAh / I_idle_avg` (h). The LiPo capacity comes from its label.

Expected (model above, not measured): E_inf_core ≈ 73.5 µJ; lp5_fast − noinfer
≈ 3 × 73.5 / η ≈ 260 µW at η = 0.85.

**Untested:** noinfer never starts the NNPA. If the input loader needs a run
between frames, the board will stall, and the Mac receiver will show no
heartbeats after the first 30 s. In that case report it, and measure with the
PPK2 zoom cross-check instead.

## Frame-rate limit and the f8/f10/f15 builds (2026-12-17, estimate, not measured)

Builds (lp=5, fast=1, idle 3 fps, AIDGE v1 params, `make ... active_fps=N`):
`bin/lp/edgeguard_lp5_f8.bin` (e7d1d812…), `edgeguard_lp5_f10.bin` (7062a249…),
`edgeguard_lp5_f15.bin` (72d6b781…). Default builds unchanged.

**Per-frame pipeline (board, 2026-12-17):**
- wake on the exposure pin → frame in NNPA memory: 69.1 ms. This is the same at 3 and 6 fps, so it is set by the sensor (exposure + readout).
- inference 32.3–33.9 ms, then post-processing 5.2–7.2 ms.

The NNPA input buffer is the CAMIF/input-loader destination, and CAMIF/ISP
clocks are off during inference. So a frame's readout must not overlap the
previous frame's inference (34 ms after it lands). With frame period T and pure
data readout R (unknown; part of the 69.1 ms is exposure):
- the next readout starts T − R after the last landing, so it needs T − R ≥ 34 ms;
- and the sensor needs T ≥ exposure + readout.

| Active rate | T | Possible? |
|---|---|---|
| 8 fps | 125 ms | **Yes**: fps_bench ran 8 fps clean (0 skipped, 0 late), lp0 2026-12-04 |
| 10 fps | 100 ms | **Only if R ≤ 66 ms**: unmeasured. Bench check: `make ... active_fps=10 lp_uart=1` (`edgeguard_lp5_f10_uart.bin`); `EG_FRAME` lines report `skipped`/`late`/`cam_missed`, and `EG_LP` reports the real fps. If frames are cut, the camera runs at 10 fps but only every 2nd frame is used (≈5 fps, worse than f8). |
| 15 fps | 66.7 ms | **No**: the measured exposure + readout (69.1 ms) is already longer than the frame period, and readout + inference (≥ 34 ms) can't overlap. It would need the readout in parallel with inference (double-buffered input), which this NNPA/input-loader setup doesn't do, plus a shorter exposure. |

**Average power** (core model above: per processed frame 69.1 ms × 0.4 mA +
33 ms × 2.1 mA + 6 ms × 1.0 mA = 103 µC = 82 µJ at 0.8 V; sleep 50 µA at 0.8 V
for the rest; camera 15 + 14.4·fps µW; nRF 48 µW at lp5). Regulator losses are
not included; divide by η ≈ 0.85 for the battery side.

| Mode | Processed fps | Core | Camera | nRF | Total | Battery side (η 0.85) |
|---|---|---|---|---|---|---|
| idle (all builds) | 3 | 274 µW | 58 µW | 48 µW | **380 µW** | 450 µW |
| active f6 (lp5_fast) | 6 | 508 µW | 101 µW | 48 µW | **657 µW** | 770 µW |
| active f8 | 8 | 664 µW | 130 µW | 48 µW | **842 µW** | 990 µW |
| active f10 (if R ≤ 66 ms) | 10 | 824 µW | 159 µW | 48 µW | **1031 µW** | 1.21 mW |
| active f15 (saturated) | ≤ 9 (cut frames) | ≤ 760 µW | 231 µW | 48 µW | **≈ 1040 µW** | 1.22 mW |
| f10 / f15, someone in view 5 % of the time | | | | | **≈ 415 µW** | 490 µW |

All are under the 2 mW target, even when active all the time. f15 costs the same
as f10 but processes no more frames: camera power is wasted on frames that are
dropped. **Recommendation:** f8 for the walk test (proven rate). Try f10 only
after the bench check shows `skipped=0 late=0`. Don't use f15.

## Battery life (estimate)

Battery current = estimated board power / (battery voltage × regulator
efficiency η). η is not known for this board, so the table shows η = 1
(ideal) and 0.8. Usable capacity is derated from the nominal:
- **CR927:** 30 mAh nominal, ≈24 mAh usable at these currents.
- **LiPo:** ≈90 % of nominal. 110 mAh and 500 mAh are example sizes that
  fit J6.

| Firmware | Battery current (CR927 3.0 V / LiPo 3.7 V, η 0.8) | CR927 | LiPo 110 mAh | LiPo 500 mAh |
|---|---|---|---|---|
| lp=0, 8 fps (1.33 mW) | 555 / 450 µA | 1.8–2.3 days | 9–12 days | 42–52 days |
| lp=3, 8 fps (0.96 mW) | 400 / 325 µA | 2.5–3.1 days | 13–16 days | 58–72 days |
| lp=4, idle (0.32 mW) | 134 / 108 µA | 7.5–9.3 days | 38–48 days | 173–216 days |
| lp=5, idle (0.19 mW) | 79 / 64 µA | 13–16 days | 65–82 days | 294–367 days |
| lp=5, 5 % active, 20 crossings/h (0.21 mW) | 86 / 70 µA | 12–15 days | 60–75 days | 269–337 days |

Ranges are η 0.8 to 1.0.

**Caveats:**
- These rest on the estimated power: redo them with the PPK2 averages
  (method B, at the battery voltage, gives the battery current directly).
- **CR927 peaks:** a coin cell this small is rated for about 0.1 mA
  continuous, and its internal resistance grows as it drains. The 30–70 ms
  per-frame peaks (inference ≈2 mA at the core, plus camera and nRF) will
  pull its voltage down. Watch the minimum EXT_VBAT during a frame with the
  PPK2 (source mode cannot show this, a real cell can). Expect usable life
  below the table, and a cut-off well before the cell is "empty" (EXT_VBAT
  min 2.0 V).
- **Which battery:** a CR927 is a demo-only option, even at lp=5. A LiPo on
  J6 runs lp=5 for months.

## VBAT in the BLE heartbeat (implemented 2026-12-10, `EG_BLE_VBAT`)

Done as planned below, with the second message type: 0x50 is sent just
before each heartbeat/boot counts message, the result is read from that
exchange, and 1 s later (`EG_BLE_VBAT_DELAY_MS`) an `0x54AD` message
`seq vbat_mv adc why` goes out (UART: `EG_BLE V seq=.. vbat=..mV adc=..`).
In lp=5 it restarts the 2 s burst, so each heartbeat advertises ~3 s instead
of 2 s (≈ +1–2 µA average). A crossing during that second delays the VBAT
message by another second so the crossing keeps its airtime. Receiver: VBAT
card, plot, CSV (`mac_receiver/README.md`).

Caveat: the nRF app samples right after enabling the divider (40 µs
acquisition). Compare the first readings with a multimeter on EXT_VBAT and
use `--vbat-scale` in the receiver if they differ.

Original plan:

The nRF can measure EXT_VBAT on **P0.28** through a VBAT/3.2 divider,
enabled with **P0.27** (user manual). The vendor nRF app already implements
`APP_SPI_GET_VBAT_OPCODE` (0x50):
- it enables the divider, takes one SAADC sample (gain 1/6, internal 0.6 V
  reference, so 3.6 V full scale at the pin), and turns the divider off again
- the 16-bit result comes back (high byte first) in the **next** SPI
  exchange's received bytes

Plan:
- **When:** send 0x50 before each heartbeat. Read `spim0_rx_buff[0..1]`
  from the following exchange: the RF bridge message, so no extra
  transaction is needed.
- **Convert:** VBAT ≈ adc / 2^res × 3.6 V × 3.2, with `res` the SAADC
  resolution set in the nRF app (check it).
- **Payload:** all 8 bytes are used (`MAX_BLE_APP_DATA_LEN` 8). Either
  replace `visible`, or send VBAT in a second message type marked by a
  different id (e.g. 0x54AD) only on heartbeats. The Mac receiver then shows
  battery voltage and, with the PPK2 curve, remaining life.


## VBAT reads 0 V on the board (2026-12-10) and the nRF fix (planned)

lp=5 UART build on a CR927 (log `board_day_logs/cr927_20261210/uart_lp5_uart.log`):
one boot, no hang, messages on time, but every reading is `adc=-2..-4` (0 V). The
nRF answers 0x50 (otherwise the bytes would be exactly 0) but samples ~0 V on
P0.28. Its app samples 40 µs after setting P0.27: the divider (or a filter cap
on it) has not settled, or the board's nRF firmware drives P0.27 with the other
polarity. Until it is fixed: `make all lp=5 vbat=0` → `bin/lp/edgeguard_lp5_novbat.bin`.

Plan for the fix (nRF52832 over SWD through the ColibryProbe, user manual 4.3.2:
Function selector switch on nRF/SWD; no J-Link needed):
1. Toolchain: `sudo apt install gcc-arm-none-eabi` (not installed yet). OpenOCD and
   `nrf52.cfg` are in `~/colibryNPU_SDK/riscv_runtime/tools/openocd`; the nRF app
   Makefile (`components_drivers/NRF52832/APP_COMMON_MODULES/Makefile`) has `flash`
   (app only) and `flash_full` (app + S132 SoftDevice).
2. Power for programming: coin cell OUT of BT1, J1 IN, probe 3.3 V (never J1 with a
   battery connected).
3. Back up first: OpenOCD `dump_image nrf52_full.bin 0x0 0x80000` and UICR
   (`0x10001000`). If APPROTECT is set the dump fails, and reprogramming means a full
   erase. The app uses an MBR and `BOOTLOADERADDR`; check that everything needed
   (MBR, SoftDevice, bootloader if any) can be restored before erasing anything.
4. Change in a copy of `examples/40_video_numbers_ble/NRF52832_APP` (not in the SDK):
   in the `APP_SPI_GET_VBAT_OPCODE` handler, after `GPIO_PINSET(VBAT_MEAS_EN_PIN)`
   wait ~5 ms (`nrf_delay_ms(5)`) before `saadc_read_vbat()`, average 4 samples.
   The SPIS stays acquired during the wait; the Colibry reads the result in the
   next exchange (≥ 1 s later), so no Colibry change.
5. `make flash` (app only, SoftDevice kept), probe switch back to Colibry, rebuild
   lp=5 with vbat=1, compare the reading with a multimeter on EXT_VBAT.

## Continuous advertising + 16/15 fps builds (2026-12-17, new EvalboardTiny)

Builds:
- `bin/lp/edgeguard_lp5_cont_f16_aidge_v2_official.bin` (+ `_uart`)
- `bin/lp/edgeguard_lp5_cont_f15_aidge_v2_official.bin` (+ `_uart`)

Make flags: `lp=5 fast=1 input_rescale=1 model_params=model_params_aidge_v2_official.h ble=cont idle_fps=5 active_fps=16|15`.

**BLE (`ble=cont`, EG_BLE_CONTINUOUS):**
- The nRF advertises every 300 ms from boot and never stops.
- The payload is rewritten at once on a count change, on a `visible` change (at most once per advert), and as a heartbeat every 1 s.
- VBAT goes out every 30 s and replaces the counts payload for about 0.7 s.
- The nRF app is unchanged.
- Receiver: `--heartbeat 2`.

**Per-frame timing on the new board** (walk_sessions/20261217_150612_newboard_b, lp5 UART, daylight):

| Phase | Time |
|---|---|
| readout | 10.5 ms |
| inference | 32.7 ms |
| post | ~5.5 ms |
| **awake per frame** | **~49 ms** |

The old board read 69 ms here, so that limit doesn't apply to this board. At 16 fps (62.5 ms) there is ~14 ms of margin; at 15 fps (66.7 ms), ~18 ms. Two risks:
- A longer exposure in dim light grows the readout. Above ~24 ms, 16 fps starts cutting frames.
- The UART twin adds ~10–15 ms of log per frame, so it can run late where the BLE build doesn't.

**Model** (same parameters as above): per frame 10.5 × 0.4 + 32.7 × 2.1 + 5.5 × 1.0 = 78 µC = 63 µJ at 0.8 V; sleep 50 µA at 0.8 V; camera 15 + 14.4·fps µW. nRF while advertising continuously: 3 µA base + 10 µA LF clock output + 50 µA advertising every 300 ms = 63 µA at 3.0 V = 189 µW (bursts: 48 µW).

| Mode | Core | Camera | nRF | Total | Battery side (η 0.85) |
|---|---|---|---|---|---|
| idle 5 fps | 344 µW | 87 µW | 189 µW | **620 µW** | **0.73 mW** |
| active 15 fps | 952 µW | 231 µW | 189 µW | **1372 µW** | **1.61 mW** |
| active 16 fps | 1012 µW | 245 µW | 189 µW | **1446 µW** | **1.70 mW** |
| 5 % of the time active at 16 fps | | | | **661 µW** | **0.78 mW** |

- **All are under 2 mW**, but 16 fps active leaves only ~0.3 mW of headroom.
- Not included: regulator quiescent current, board LEDs, leakage, and the real PAG7920 figure. A PPK2 measurement decides.
- Continuous advertising costs ~140 µW more than bursts, about +20 % at idle.
