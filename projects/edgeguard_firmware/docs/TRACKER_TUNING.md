# Tracker tuning on recorded walk sessions (2026-12-17)

## Host tests
`make test` failed 3 checks (`test_cross_both_directions` ×2,
`test_two_people_opposite`) since before 2026-12-16.
- **Cause:** `eg_init`/`eg_reset` don't clear `no_new_tracks` (set per frame by the
  background gate in main.c). The tests keep `eg_state_t` on the stack, so it held
  garbage and blocked every new track.
- **Board impact:** none. The firmware's `eg` is static, so it starts zeroed.
- **Fix:** `memset` in the test's `setup()`. The firmware is unchanged, so its
  binaries stay identical. Now `make test`: all postproc and background tests pass.

## Replay tool
`test/replay_tracker.c` (`make test/replay_tracker`) links `edgeguard_postproc.c`
unchanged and feeds the logged `F` boxes into `eg_track`, as main.c does after
the background gate:
- frames missing from the log (EG_SKIP) are replayed as empty frames;
- frames logged as `EG_BG <f> st=hold` get no new tracks;
- a reboot (frame number drops) starts a fresh tracker.

`tools/tune_tracker.py` converts ms settings to frames at each session's fps (as
`apply_fps`) and scores each test phase against its expected in/out.

**Fidelity:** the newest session (20261207_board_A, near-current firmware)
replays to the board's exact totals, 4 in / 4 out. Older sessions differ from
their board totals because they were recorded with older tracker versions
(v0–v3 in `tools/walk_report.py`). The old Python replay in walk_report.py
doesn't reproduce current boards either (e.g. 18/15 vs 8/8), so it is not
used for tuning.

**Scoring rules:**
- Only phases the log covers are scored (≥ 50 % of their frames present).
- The session's first phase isn't scored: the tester walks out of view there.
- A count in the first 3 s after a walk phase ends belongs to that walk. A
  crossing is confirmed up to ~2 s after the line at 2 fps, and it otherwise
  showed up as a "false count" in the next WAIT phase.

## Result (`docs/tracker_tuning_20261217.txt`, `.json`)
Grid: score {50,55,60} × hysteresis {4,8,12} px × side confirmation {1 frame,
250, 500, 750 ms} × min travel {10,20,30,40} px × match distance {30,40,50,60} px
= 576 configurations, 8 sessions, 61 scored phases (31 walks).

| | phases ok | walks ok | count error | false counts (0/0 phases) |
|---|---|---|---|---|
| current app_config.h (0.50, 8, 500 ms, 30, 30) | 39/61 | 11/31 | 35 | 3 |
| best (0.55, 12, 750 ms, 20, 30) | 40/61 | 11/31 | 31 | 2 |

- **No configuration reaches zero false counts.** The 2 left are in
  20261204_142307 "WAIT out of view" phases.
- **Gain is marginal.** Most missed walks have too few detections to form a track
  at all. In 20261207_board_A, both the board and the replay count far fewer
  passes than walked. That's a detection / frame-rate problem, not a tracker one:
  most logs are edgeguard_v2 at 2 fps.

The best values are in `tracker_tuned.h`, opt-in with `make ... tracker=tuned`
(`bin/lp/edgeguard_lp5_fast_aidge_v1_tuned*.bin`). **The default build is
unchanged.**

**Recommendation:** don't adopt these yet. Record new walk sessions with
`edgeguard_lp5_fast_aidge_v1_uart.bin` (aidge_v1 detector, 3/6 fps, UART log with
`uart_log.py`), then re-run `python3 tools/tune_tracker.py`.
