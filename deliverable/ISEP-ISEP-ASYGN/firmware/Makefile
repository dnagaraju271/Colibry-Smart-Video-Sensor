# EdgeGuard firmware — build with the ColibryNPU SDK runtime.
#
#   make final                                     # THE delivered build (BLE only, 15 fps, Aidge int8 model)
#                                                  #   -> bin/edgeguard_lp5_cont_f15_idle15_aidge_v2_official.bin
#   make all board=EVBTINY                         # full pipeline (EG_MODE_RUN) with the UART log, for the bench
#   make all board=EVBTINY mode=stream             # camera streaming only
#   make all board=EVBTINY mode=calibrate          # one-frame NNPA dump
#   make all board=EVBTINY lp=5                    # low-power build (lp=1..5 = cumulative power-saving steps)
#   make all board=EVBTINY lp=5 lp_uart=1          # same logic with the UART log (bench check)
#   make all board=EVBTINY lp=5 vbat=0             # without the VBAT message
#   make all board=EVBTINY lp=5 fast=1             # idle 3 / active 6 fps, relaxed wake tracking
#   make all board=EVBTINY lp=5 fast=1 noinfer=1   # power: everything but the NNPA inference
#   make check_model                               # model_params.h belongs to the shipped .nnpa (md5)
#   make test                                      # host unit tests (no board, no SDK)
#
# Every "make all" checks the model first (stops before compiling), unless model_params=other.h is given.
# Set COLIBRY_SDK_PATH if the SDK is not at ~/colibryNPU_SDK.

board ?= EVBTINY
mode ?= run
# lp: low-power step 0..5 (app_config.h)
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
# Per frame the chip needs readout + ~33 ms inference + ~6 ms post-processing in
# sequence; with the ~10 ms readout of the current board, 15 fps fits.
ifneq ($(active_fps),)
CFLAGS += -DEG_LP_ACTIVE_FPS=$(active_fps)
endif
# input_rescale=1 (default): copy the model's required input scaling into INPUT_DATA_RESCALE
# (needed by the official aidge_export_colibry int8 .nnpa: 7-bit input ~128 + p/2)
input_rescale ?= 1
ifeq ($(input_rescale),1)
CFLAGS += -DEG_APPLY_INPUT_RESCALE=1
endif
# ble=cont: continuous advertising (300 ms) with live payload updates, not bursts (EG_BLE_CONTINUOUS)
ifeq ($(ble),cont)
CFLAGS += -DEG_BLE_CONTINUOUS=1
endif
# live=1: live-view build (EG_T per frame, preview every 2nd frame, UART at 1 Mbaud)
ifeq ($(live),1)
CFLAGS += -DEG_LIVE_TIMING=1 -DEG_PREVIEW_EVERY=2 -DEG_UART_BAUD=1000000
endif
# video_fps=N: camera frame rate at boot (lp<4 builds)
ifneq ($(video_fps),)
CFLAGS += -DEG_VIDEO_FPS=$(video_fps)
endif
# noinfer=1: no NNPA inference (power measurement build)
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

ifeq ($(mode),stream)
CFLAGS += -DEG_MODE=EG_MODE_STREAM_ONLY
else ifeq ($(mode),calibrate)
CFLAGS += -DEG_MODE=EG_MODE_CALIBRATE
else
CFLAGS += -DEG_MODE=EG_MODE_RUN
endif

# The SDK is needed for board builds only (not for test / check_model).
ifeq ($(filter test check_model,$(MAKECMDGOALS)),)
include ${COLIBRY_SDK_PATH}/components_drivers/BOARDS/colibry_board.mk
# The SDK's colibry_board.mk lists LIS2DW12/lis2dw12.c but the SDK ships lis2dw12.cpp.
# Use whichever exists, without editing the SDK.
ifeq ($(wildcard ${COLIBRY_SDK_PATH}/components_drivers/LIS2DW12/lis2dw12.c),)
APP_SRCS := $(subst lis2dw12.c,lis2dw12.cpp,$(APP_SRCS))
endif
include ${COLIBRY_SDK_PATH}/riscv_runtime/runtime.mk
endif

custom:

.PHONY: check_model final test

# model_params.h must belong to the .nnpa flashed at 0x20000: EG_MODEL_NNPA_MD5 == md5 of $(NNPA).
# "make all" (or plain "make") checks it before compiling anything, unless model_params=other.h.
NNPA ?= bin/edgeguard_aidge_v2_official_int8.nnpa
MODEL_MD5_WANT := $(shell sed -n 's/.*EG_MODEL_NNPA_MD5 *"\([0-9a-f]*\)".*/\1/p' model_params.h)
MODEL_MD5_GOT := $(firstword $(shell md5sum $(NNPA) 2>/dev/null || md5 -r $(NNPA) 2>/dev/null))
ifeq ($(model_params),)
ifneq ($(filter all,$(or $(MAKECMDGOALS),all)),)
ifneq ($(MODEL_MD5_WANT),$(MODEL_MD5_GOT))
$(error check_model: FAILED: model_params.h is for md5 $(MODEL_MD5_WANT), $(NNPA) has md5 '$(MODEL_MD5_GOT)')
endif
endif
endif
check_model:
	@if [ -z "$(MODEL_MD5_GOT)" ] || [ "$(MODEL_MD5_WANT)" != "$(MODEL_MD5_GOT)" ]; then \
	  echo "check_model: FAILED: model_params.h is for md5 $(MODEL_MD5_WANT), $(NNPA) has md5 '$(MODEL_MD5_GOT)'"; exit 1; \
	fi; \
	echo "check_model: OK, model_params.h matches $(NNPA) ($(MODEL_MD5_GOT))"

# The delivered build: lp=5, continuous BLE, 15 fps idle and active, official Aidge int8 model.
FINAL_BIN = bin/edgeguard_lp5_cont_f15_idle15_aidge_v2_official.bin
final:
	$(MAKE) clean
	$(MAKE) all board=EVBTINY lp=5 fast=1 input_rescale=1 ble=cont idle_fps=15 active_fps=15
	@echo "check_model: OK, model_params.h matches $(NNPA) ($(MODEL_MD5_GOT))"
	cp build/edgeguard_flash_copy.bin $(FINAL_BIN)
	@(md5sum $(FINAL_BIN) 2>/dev/null || md5 -r $(FINAL_BIN))

test:
	cc -O2 -Wall -Wextra -Werror -I. edgeguard_postproc.c test/test_postproc.c -lm -o test/test_postproc
	./test/test_postproc
	cc -O2 -Wall -Wextra -Werror -I. -Itest eg_bg.c test/test_bg.c -o test/test_bg
	./test/test_bg
