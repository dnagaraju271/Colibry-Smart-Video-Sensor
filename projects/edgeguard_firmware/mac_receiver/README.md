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
