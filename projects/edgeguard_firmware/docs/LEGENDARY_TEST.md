# Legendary attempt: board test checklist (1 hour, one person)

Prepared 2026-12-20. Nothing here has been flashed or measured yet. The deliverable
(`deliverable/ISEP-ISEP-ASYGN`) stays unchanged until these numbers are measured.

## What is being tested

| Build | File (`bin/lp/`) | md5 | Goal |
|---|---|---|---|
| **A** | `edgeguard_lp5_cont_f15_idle5_expo16_aidge_v2_board128.bin` | `76dd38915f3ab766f138a0d88b8c0569` | power < 2 mW |
| **B** | `edgeguard_lp5_cont_f16_idle5_expo16_aidge_v2_board128.bin` | `75c5120eceb76a3a494e9aef8577b0dc` | FPS > 15 (optional) |
| A + UART log | `..._f15_idle5_expo16_aidge_v2_board128_uart.bin` | `ee2e3d0277768df63e8750fe4c7b0492` | exposure check only, not for power |
| B + UART log | `..._f16_idle5_expo16_aidge_v2_board128_uart.bin` | `6bdd145780e69618f4e274a927a97b2d` | exposure check only, not for power |
| **Model** (both) | `models/edgeguard_aidge_v2_board128_int8.nnpa` | `775d8e94bdba47244ac0bd9a27ae713f` | flash at 0x20000 |

Rebuild: `tools/build_legendary.sh`, which first checks that `model_params_aidge_v2_board128.h` matches the `.nnpa`.

**The firmware and the model must be flashed as a pair.** The firmware decodes the output with the
model's scale (0.138136 here, 0.135583 for the deliverable's model). To go back to the deliverable,
flash both of its files: `edgeguard_aidge_v2_official_int8.nnpa` (bcc426cf…) and
`edgeguard_lp5_cont_f15_idle15_aidge_v2_official.bin` (afbd8569…).

### What changed compared with the measured deliverable build (lp5_cont_f15_idle15)

1. **Idle at 5 fps.** With nobody in view for 3 s, the board drops to 5 fps. It goes back to 15 fps (A)
   or 16 fps (B) on the first detection. For 3 s after waking, the threshold is relaxed. Same as the
   `lp5_cont_f15` build of 2026-12-17.
2. **Exposure cap of 16 ms at all frame rates.** `make ... expo_cap_us=16000` writes the PAG7920LT
   auto-exposure ceiling `R_AE_MaxExpo` (bank 4, regs 0x48–0x4B). The register map comes from OpenMV's
   PAG7920 driver, because the SDK has no exposure code ("TODO").
   - Without the cap, the SDK leaves the ceiling at 790,000 = **65.8 ms** at every frame rate.
     That value equals the 15 fps frame time minus 10,000, as in OpenMV, and `startVideoMode()` never
     changes it. So idle at 5 fps could already not expose longer than 15 fps could. The ceiling *as
     configured* was the same at both rates.
   - The cap instead limits exposure to what 15 fps actually used in our sessions. Exposure plus
     readout was 21 ms on average and 25 ms at most at 15 fps, and readout is about 9–10 ms, so
     exposure was about 16 ms or less.
   - Effect: in dim light the AE keeps exposures at 16 ms or less and adds gain instead. Images get
     a bit noisier but walkers stay sharp, at 5 fps as at 15 fps.
   - The cap also applies when active, so the image doesn't change at the idle→active switch (where
     the background model would see a jump). It also keeps exposure plus readout inside the 16 fps
     frame budget. To cap only while idle, rebuild with `expo_cap_active=0`.
3. **Model:** same network, same `.nnpa` size and cycles (18,112 B; 1,269,976 cycles), recalibrated
   on 128 board-camera frames only. Offline, on the 93 held-out board test frames with the firmware's
   decoder, F1 at the 0.50 threshold is **0.810**, up from 0.786.
4. **Thresholds unchanged:** 0.50 active, 0.40 in the idle / fast-wake window.
5. **Board FPS over BLE (`ble_fps=1`).** The battery message, every 30 s, now carries the processed
   frame rate over the last 30 s. It shows on the page as **Board FPS**. Use the receiver in
   `projects/edgeguard_firmware/mac_receiver/`: the deliverable's receiver doesn't know this field
   and would show a wrong battery voltage.

### Expected values (estimates, from docs/POWER.md)

The POWER.md model gives, on the battery side:
- 0.73 mW idle at 5 fps;
- 1.61 mW active at 15 fps;
- 1.70 mW active at 16 fps.

The measured deliverable build, a constant 15 fps, drew **0.59 mA × 3.7 V = 2.18 mW**. The model
therefore misses about 0.57 mW (×1.36), from regulators, LEDs and the real camera current. Corrected
with that offset or that factor:

| State | Estimate | Current at 3.7 V |
|---|---|---|
| Idle, 5 fps, nobody in view | **1.0–1.3 mW** | **0.27–0.35 mA** |
| Active, 15 fps (A) | 2.2 mW (as measured) | 0.59 mA |
| Active, 16 fps (B) | 2.3 mW | 0.61–0.63 mA |
| Average, someone in view 5 % of the time (A) | 1.05–1.35 mW | 0.28–0.37 mA |

**2 mW at 3.7 V = 0.54 mA.**
- Idle should be well under it.
- Active at 15 fps was measured above it, and this model can't run 15 inferences per second
  under 2 mW.
- The "< 2 mW" result is therefore the **idle / average** power, which stays under 2 mW as long as
  someone is in view less than about 75 % of the time.
- Report idle and active separately, and say which one is under 2 mW.

### B: is 16 fps possible?

**Yes, but with little margin.** At 16 fps the frame period is 62.5 ms. Each processed frame needs,
in sequence (2026-12-17 logs):
- exposure + readout: 18.6 ms mean, 17–26 ms range;
- inference: 32.7 ms;
- post-processing: about 4–5.5 ms.

That totals about 55–57 ms, leaving 5–7 ms.
- A frame whose exposure + readout goes above about 25 ms overlaps the inference and is skipped.
- The earlier `active_fps=16` session (no cap) processed **15.33 fps**, timed by the host over 250
  frames, against 15.06 for the 15 fps builds. That is about 4 % of the sensor's 16 frames skipped,
  but still above 15.
- With the 16 ms cap, exposure + readout should stay at or below about 25 ms, so B should land between
  15.3 and 16 fps.
- A dark room makes it worse; daylight makes it better.
- The **Board FPS** on the page settles it. Only a value above 15.0 while active counts as "> 15".

---

## Checklist (≈ 60 min)

**You need:**
- the board with the PAG7920 camera;
- the ColibryProbe and its USB cable;
- the Linux PC with the SDK flash tool;
- the Mac with `projects/edgeguard_firmware/mac_receiver/`;
- a charged 3.7 V LiPo with a JST ZH lead to J6;
- the multimeter and 2 test leads;
- a clear passage about 3 m wide in front of the camera;
- a pen, to fill in the result table below.

### 0. Prepare (5 min)
- [ ] On the PC, check the files:
  ```bash
  cd ~/Colibry-Smart-Video-Sensor/projects/edgeguard_firmware
  md5sum models/edgeguard_aidge_v2_board128_int8.nnpa bin/lp/edgeguard_lp5_cont_f1[56]_idle5_expo16_aidge_v2_board128.bin
  ```
  They must match the table at the top.
- [ ] Stop every program that uses the probe: serial console, `live_web.py`, `uart_log.py`. Stop
  them by PID, not with `pkill -f`.

### 1. Flash model + A (10 min), board on the probe
- [ ] J1 in, probe on USB, board powered (PWR_OFF toggled on).
- [ ] Flash:
  ```bash
  FLASH=~/colibryNPU_SDK/riscv_runtime/tools/bin_loader/colibry-flashtool.py
  sudo ~/colibry-flash-env/bin/python $FLASH models/edgeguard_aidge_v2_board128_int8.nnpa 0x20000 -i spi
  sudo ~/colibry-flash-env/bin/python $FLASH bin/lp/edgeguard_lp5_cont_f15_idle5_expo16_aidge_v2_board128.bin 0x0 -i spi
  ```
- [ ] Press PWR_OFF twice (off, on). PWR_OFF toggles, so check the board is really on: LED blink at
  boot.
- [ ] On the Mac:
  ```bash
  cd projects/edgeguard_firmware/mac_receiver
  python3 edgeguard_ble_web.py
  open http://127.0.0.1:8080
  ```
  The page must show **connected**, In 0, Out 0. Leave it running for the whole test.

### 2. Wire the meter on the battery (5 min)
- [ ] Power off. **Unplug the ColibryProbe.** **Remove J1.** Leave BT1 (coin cell) empty. Set S1 to
  **EXT_VBAT**.
- [ ] Multimeter: **DC mA, 60 mA range**, red lead in the **mA** jack (not 10 A), black lead in COM.
- [ ] Wiring, in series on the battery **+**:
  ```
  LiPo +  ──►  meter mA jack   meter COM  ──►  J6 +   (EXT_VBAT)
  LiPo −  ────────────────────────────────►  J6 −   (GND)
  ```
  **Check the J6 polarity on the board before plugging in.**
- [ ] Measure the LiPo voltage once with the meter on V DC (leads moved back to V). Write it down
  (V_bat). Then rewire the meter as above for current.
- [ ] On the 60 mA range the meter reads 0.01 mA steps. About 0.3 mA is readable to ±3 %.

### 3. Boot and learn the background (1 min)
- [ ] Connect the LiPo. The board boots. Leave the camera's view **empty for 15 s**: the background
  learns at 5–6 s.
- [ ] The page reconnects (it may say "reconnecting" for a few seconds).

### 4. Idle current, A (3 min)
- [ ] Keep nobody in view. The board drops to 5 fps 3 s after the last detection.
- [ ] Wait 70 s. The page's **Board FPS** should then read about **5.0**. It updates every 30 s, so
  wait for an update that falls entirely in the empty period.
- [ ] Read the current for **60 s**. Note the typical value and the min/max. Use the meter's AVG or
  MIN/MAX mode if it has one. Brief peaks every 300 ms (BLE) are normal.
- [ ] Expected: **0.27–0.35 mA**.

### 5. Active current and FPS, A (4 min)
- [ ] Walk back and forth through the view at 2–3 m for **60 s**. Read the meter as you pass it: put
  it where you can see it from the path, or use its MAX/AVG hold.
- [ ] Alternative, steadier reading: stand in view and keep moving a little (detections keep the
  active rate).
- [ ] Stay in view at least **70 s**, so one full 30 s window falls in the active period. **Board
  FPS** about **15.0** for A.
- [ ] Expected: about **0.59 mA**.

### 6. Counting, A (10 min)
- [ ] Walk **5 times across in** (towards the image's left) and **5 times across out** (towards the
  right): full width, normal walking speed, one person, at least 5 s between crossings. Start each
  crossing from outside the view, so the first crossings start from idle (5 fps): that's what the
  exposure cap is for.
- [ ] After each crossing, write down In / Out from the page. Target: **In 5, Out 5**.
- [ ] Afterwards, check that Board FPS is back to about 5 once the view has been empty for 70 s.

### 7. B: 16 fps (15 min)
- [ ] Disconnect the LiPo. Put J1 back, plug in the probe, power on (PWR_OFF).
- [ ] Flash **only the firmware**. The model at 0x20000 is the same.
  ```bash
  sudo ~/colibry-flash-env/bin/python $FLASH bin/lp/edgeguard_lp5_cont_f16_idle5_expo16_aidge_v2_board128.bin 0x0 -i spi
  ```
- [ ] Repeat steps 2–6 (shorter: idle 60 s, active 60 s, 5 in + 5 out).
- [ ] **Board FPS while active:**
  - **above 15.0** means 16 fps gave more than 15;
  - 15.0 or less means it did not: write the value down.

### 8. Optional: exposure readback (10 min, probe connected, no power reading)
- [ ] J1 in, probe on USB. Flash the `_uart` twin of A (or B):
  `... edgeguard_lp5_cont_f15_idle5_expo16_aidge_v2_board128_uart.bin 0x0 -i spi`
- [ ] Start the logger:
  `sudo ~/colibry-flash-env/bin/python tools/uart_log.py run walk_sessions/$(date +%Y%m%d_%H%M%S)_legendary_expo`
- [ ] Every 10 frames the log shows:
  - `EG_EXPO now=<µs> cap=16000 fps=<5|15>`: `now` must stay **≤ 16000** at both rates;
  - `EG_LP ... read=...`: the exposure + readout time.
- [ ] Do 2–3 crossings, then stop the logger with Ctrl+C.

### 9. Put the board back (2 min)
- [ ] Leave it on A, or flash the deliverable pair back (model **and** firmware, see the top).

---

## Results (fill in)

| | A (15 fps) | B (16 fps) |
|---|---|---|
| V_bat (V) | | |
| Idle current, 60 s, nobody in view (mA) | | |
| Idle power = V × I (mW) | | |
| Board FPS, idle | | |
| Active current, walking (mA) | | |
| Active power (mW) | | |
| Board FPS, active | | |
| Counts after 5 in + 5 out (In / Out) | / | / |
| EG_EXPO now, idle / active (µs), optional | / | / |
| Notes (light: daylight / lamp / dim) | | |
