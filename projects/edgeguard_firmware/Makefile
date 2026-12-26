# EdgeGuard firmware — build with the ColibryNPU SDK runtime.
#
#   make all board=EVBTINY                         # full pipeline (EG_MODE_RUN)
#   make all board=EVBTINY mode=stream             # camera streaming only
#   make all board=EVBTINY mode=calibrate          # one-frame NNPA dump
#   make all board=EVBTINY mode=bgtest             # eg_bg.c unit test on the board CPU
#   make nnpa bitstream=path/to/detector.nnpa      # program model in flash (0x20000)
#   make all board=EVBTINY lp=5                    # low-power build (lp=1..5 = steps, docs/POWER.md)
#   make all board=EVBTINY lp=5 lp_uart=1          # same logic with the UART log (bench check)
#   make all board=EVBTINY lp=5 vbat=0             # without the VBAT message
#   make all board=EVBTINY lp=5 fast=1             # idle 3 / active 6 fps, relaxed wake tracking
#   make all ... model_params=model_params_aidge_v1.h   # another model's output quantization
#   make all board=EVBTINY lp=5 fast=1 noinfer=1   # power: everything but the NNPA inference
#   make test                                      # host unit tests (no board)
#
# Set COLIBRY_SDK_PATH if the SDK is not at ~/colibryNPU_SDK.

board ?= EVBTINY
mode ?= run
# lp: low-power step 0..5 (app_config.h, docs/POWER.md)
# lp_uart=1: keep the UART log in an lp build (bench logic check)
lp ?= 0
lp_uart ?= 0
# vbat=0: no VBAT request/message after heartbeats (EG_BLE_VBAT, app_config.h)
vbat ?= 1
# fast=1 (lp=5): idle 3 fps, active 6 fps, relaxed tracking right after the
# wake (EG_LP_FAST, app_config.h); idle_fps=N overrides the idle rate
fast ?= 0
ifneq ($(lp),0)
ifeq ($(lp_uart),0)
uart_printf = 0
endif
endif
uart_printf ?= 1

COLIBRY_SDK_PATH ?= $(HOME)/colibryNPU_SDK

APP = edgeguard
APP_SRCS = ./main.c ./edgeguard_postproc.c ./eg_bg.c

CFLAGS = -O2 -I$(CURDIR)
CFLAGS += -DBLE_DEMO_VERSION
CFLAGS += -DEG_LOW_POWER=$(lp) -DEG_LP_UART=$(lp_uart) -DEG_BLE_VBAT=$(vbat) -DEG_LP_FAST=$(fast)
# active_fps=N (lp>=4): frame rate after a detection (default 6 with fast=1, else 4).
# Per frame the chip needs ~69 ms readout + 34 ms inference + 6 ms post = ~109 ms
# in sequence, so above ~9 fps frames are dropped (docs/POWER.md "Frame-rate limit").
ifneq ($(active_fps),)
CFLAGS += -DEG_LP_ACTIVE_FPS=$(active_fps)
endif
# input_rescale=1: copy the model's required input scaling into INPUT_DATA_RESCALE
# (needed by the official aidge_export_colibry int8 .nnpa: 7-bit input ~128 + p/2)
ifeq ($(input_rescale),1)
CFLAGS += -DEG_APPLY_INPUT_RESCALE=1
endif
# tracker=tuned: tracker values from tools/tune_tracker.py (tracker_tuned.h; opt-in)
ifeq ($(tracker),tuned)
CFLAGS += -include $(CURDIR)/tracker_tuned.h
endif
# ble=cont: continuous advertising (300 ms) with live payload updates, not bursts (EG_BLE_CONTINUOUS)
ifeq ($(ble),cont)
CFLAGS += -DEG_BLE_CONTINUOUS=1
endif
# live=1: live-view build (EG_T per frame, preview every 2nd frame, UART 1 Mbaud; live_web.py --baud 1000000)
ifeq ($(live),1)
CFLAGS += -DEG_LIVE_TIMING=1 -DEG_PREVIEW_EVERY=2 -DEG_UART_BAUD=1000000
endif
# video_fps=N: camera frame rate at boot (lp<4 builds)
ifneq ($(video_fps),)
CFLAGS += -DEG_VIDEO_FPS=$(video_fps)
endif
# noinfer=1: no NNPA inference (power measurement build, docs/POWER.md)
ifeq ($(noinfer),1)
CFLAGS += -DEG_NO_INFER=1
endif
# map=1: linker map in build/edgeguard_link.map (the SDK has it commented out)
ifeq ($(map),1)
APP_LDFLAGS += -Wl,-Map=$(CURDIR)/build/edgeguard_link.map
endif
ifneq ($(model_params),)
CFLAGS += -DEG_MODEL_PARAMS_FILE=\"$(model_params)\"
endif
ifneq ($(idle_fps),)
CFLAGS += -DEG_LP_IDLE_FPS=$(idle_fps)
endif
# expo_cap_us=N: camera auto-exposure ceiling N us (PAG7920LT R_AE_MaxExpo; default:
# the SDK's 65.8 ms at every rate). expo_cap_active=0: cap only at the idle rate.
# ble_fps=1: the VBAT message (every 30 s with ble=cont) carries the processed fps x100
# in its adc field (why 'b'/'h'); mac_receiver shows it as "Board FPS"
ifeq ($(ble_fps),1)
CFLAGS += -DEG_BLE_FPS=1
endif
ifneq ($(expo_cap_us),)
CFLAGS += -DEG_CAM_MAX_EXPO_US=$(expo_cap_us)
endif
ifneq ($(expo_cap_active),)
CFLAGS += -DEG_CAM_EXPO_CAP_ACTIVE=$(expo_cap_active)
endif

ifeq ($(mode),bgtest)
# Background-model unit test on the board's CPU (prints EG_BGTEST PASSED/FAILED)
APP_SRCS = ./test/bg_board_main.c ./test/test_bg.c ./eg_bg.c
CFLAGS += -DEG_BG_ON_BOARD -I$(CURDIR)/test
else ifeq ($(mode),stream)
CFLAGS += -DEG_MODE=EG_MODE_STREAM_ONLY
else ifeq ($(mode),calibrate)
CFLAGS += -DEG_MODE=EG_MODE_CALIBRATE
else
CFLAGS += -DEG_MODE=EG_MODE_RUN
endif

ifneq ($(MAKECMDGOALS),test)
include ${COLIBRY_SDK_PATH}/components_drivers/BOARDS/colibry_board.mk
# The SDK's colibry_board.mk lists LIS2DW12/lis2dw12.c but the SDK ships lis2dw12.cpp.
# Use whichever exists, without editing the SDK.
ifeq ($(wildcard ${COLIBRY_SDK_PATH}/components_drivers/LIS2DW12/lis2dw12.c),)
APP_SRCS := $(subst lis2dw12.c,lis2dw12.cpp,$(APP_SRCS))
endif
include ${COLIBRY_SDK_PATH}/riscv_runtime/runtime.mk
endif

custom:

.PHONY: test
# Host replay of logged boxes through the tracker (tools/tune_tracker.py)
test/replay_tracker: edgeguard_postproc.c test/replay_tracker.c
	cc -O2 -Wall -Wextra -Werror -I. edgeguard_postproc.c test/replay_tracker.c -lm -o test/replay_tracker

test:
	cc -O2 -Wall -Wextra -Werror -I. edgeguard_postproc.c test/test_postproc.c -lm -o test/test_postproc
	./test/test_postproc
	cc -O2 -Wall -Wextra -Werror -I. -Itest eg_bg.c test/test_bg.c -o test/test_bg
	./test/test_bg
