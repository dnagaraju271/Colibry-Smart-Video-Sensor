# EdgeGuard BLE receiver (Mac)

Scans for the board's BLE advertising (company `0xABAA`, payload id `0x54AC`)
and shows people in/out on a local page: http://127.0.0.1:8080

Payload (8 bytes after the company ID, little-endian):
`id(2)=0x54AC | seq(1) | in(2) | out(2) | visible(1)`.
The board sends on boot, on each crossing, on a count reset and every 10 s
(heartbeat, `EG_BLE_HEARTBEAT_MS`). Each message has a new `seq`; the UART
prints the same message as `EG_BLE <B|C|R|H> seq=.. in=.. out=.. visible=..`.
The nRF repeats the advertisement every 300 ms (always: the vendor app never
uses its 1.8 s interval), so a change shows on the page within ~1–2 s.
Low-power firmware (`lp=5`) advertises only for 2 s after each message and
sends a heartbeat every 30 s: start the receiver with `--heartbeat 30`.
The continuous-advertising firmware (`edgeguard_lp5_cont_*.bin`, `make ... ble=cont`) advertises every
300 ms all the time, updates the payload at once on each count change and sends a heartbeat every 1 s:
use the default `--heartbeat 2` ("no heartbeat" after 5 s).

macOS reports a device's adverts for only ~5 s after a scan starts, and restarting the same
scanner does not reset that. So on macOS the receiver builds a **fresh scanner every 1.5 s**
(`--scan-cycle`), starts it with AllowDuplicates, then stops the previous one: the scans overlap
and one is always running. App Nap is switched off for the process, so this keeps working with
Safari in front. Every advert is printed (`HH:MM:SS.mmm ADV +0.31s seq=.. new|rep s#<scanner>`,
`--quiet` = off), and the page shows **Last advert** (s ago), **Max gap · last min**,
**Adverts / s** and **Max gap · whole run** (red above 2 s).

## Connection mode (default since 2026-12-18)

The receiver connects to the board and subscribes to notifications. The nRF app
(`components_drivers/NRF52832/APP_COMMON_MODULES/src/ble/ble_funcs.c`) has one vendor service,
`3cee0003-b206-de4e-78f1-4cf912a7ce51`, with one characteristic, `3cee0101-b206-de4e-78f1-4cf912a7ce51`
("demo data": 8 bytes, read + notify, no write). For every SPI bridge packet (opcode `0x9B`) it
sets that value and notifies it. So a notification carries the same 8 bytes as the advert:
`0x54AC` counts and `0x54AD` VBAT. **No firmware change is needed on either chip:** with `ble=cont`
the Colibry sends counts every 1 s and on each change.

- Scanning is used only to find `ColibryNPU`. Its adverts count as data until the connection is up.
- The receiver reconnects when the link drops, or when no notification arrives for `--reconnect-after`
  seconds (default 15).
- Page states: **connected** (with how long), **reconnecting…**, **searching for board…**. The red
  **connected · no data** shows only after 5 s without data while connected.
- Console lines: `NTF +1.00s seq=..` for each notification, `CONNECTED`, `DISCONNECTED (reason)`, and a
  summary every 30 s.
- While connected, the nRF does **not advertise**: its app allows one connection as a peripheral only.
  Phones and nRF Connect don't see the board until the Mac disconnects.
- `--mode scan` gives the old adverts-only receiver. `--address` picks one board (on macOS a bleak UUID,
  not the MAC).

## Copy and run (on the Mac)

```bash
mkdir -p ~/edgeguard_mac_receiver
scp nagaraju@192.168.64.3:Colibry-Smart-Video-Sensor/projects/edgeguard_firmware/mac_receiver/{edgeguard_ble_web.py,index.html} ~/edgeguard_mac_receiver/
cd ~/edgeguard_mac_receiver
python3 edgeguard_ble_web.py --demo     # page test without Bluetooth, Ctrl+C to stop
python3 edgeguard_ble_web.py            # real board
open http://127.0.0.1:8080
```

First real run: allow Bluetooth for Terminal when macOS asks
(System Settings > Privacy & Security > Bluetooth), then start it again.

Options: `--raw` prints every advertisement seen (debug), `--port N`,
`--host 0.0.0.0` (open the page from a phone on the same Wi-Fi),
`--log FILE` (default `edgeguard_ble_log.csv` next to the script, `--log ''` = off).

Page states: **receiving** (a new message within 2.5 heartbeats = 25 s),
**no heartbeat** (older), **waiting for board** (nothing yet).

## Battery voltage (VBAT)

Firmware with `EG_BLE_VBAT` (app_config.h) sends a second message about 1 s
after each heartbeat and after boot:
`id(2)=0x54AD | seq(1) | vbat_mv(2) | adc(2, signed) | why(1, 'H'/'B')`.
The nRF measures EXT_VBAT (opcode 0x50: divider VBAT/3.2 on P0.28, enabled by
P0.27, SAADC 12 bit, 3.6 V full scale), so mV = adc × 45 / 16.

The page shows the voltage, a plot over the whole test, the trend (mV/h, over
the last `--fit-hours`) and a linear estimate of the time until `--cutoff`.
Every reading goes to `--vbat-log` (default `edgeguard_vbat_log.csv`:
`time, unix, seq, vbat_mv, adc, why, rssi`). On start the receiver reloads that
file, so it can be restarted during a long test. **Use a new file per battery
test**, e.g.:

```bash
python3 edgeguard_ble_web.py --heartbeat 2 --vbat-log lipo_<capacity>_$(date +%Y%m%d).csv --cutoff 3300
```

- `--cutoff`: "empty" voltage in mV (3300 default, LiPo near empty; 2200 for the CR927 coin cell,
  just above the board's 2.0 V EXT_VBAT minimum).
- **Restarts** (brown-out on a coin cell): counted when a boot VBAT reading (`B`) arrives after
  earlier readings, or when the counts `seq` jumps back to a fresh boot's 0..15. The two signs of
  one boot (within 5 s) count once. Each restart is printed (`*** BOARD RESTARTED`), shown on the
  page and written to `<vbat-log>_restarts.csv` (`time, unix, how, seq, last_vbat_mv`).
  A reboot loop so fast that the board never sends a message cannot be seen over BLE.
- VBAT is sampled at the heartbeat, between frames: it is the resting voltage, not the minimum
  during inference or a BLE burst (only a scope or PPK2 shows that sag).
- `--vbat-scale`: calibration factor = multimeter mV / board mV (measure EXT_VBAT once).
- The estimate is linear: a LiPo stays flat for most of its life and then
  falls fast, so it reads optimistic early on. Trust the curve shape and the
  measured mV/h, not the number, until the test has run for a day or more.
- Keep the Mac awake (`caffeinate -dimsu python3 edgeguard_ble_web.py ...`),
  otherwise scanning stops when it sleeps and the log has gaps.
