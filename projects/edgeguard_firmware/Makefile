# EdgeGuard firmware — build with the ColibryNPU SDK runtime.
#
#   make all board=EVBTINY                         # full pipeline (EG_MODE_RUN)
#   make all board=EVBTINY mode=stream             # camera streaming only
#   make all board=EVBTINY mode=calibrate          # one-frame NNPA dump
#   make nnpa bitstream=path/to/detector.nnpa      # program model in flash (0x20000)
#   make test                                      # host unit tests (no board)
#
# Set COLIBRY_SDK_PATH if the SDK is not at ~/colibryNPU_SDK.

uart_printf ?= 1
board ?= EVBTINY
mode ?= run

COLIBRY_SDK_PATH ?= $(HOME)/colibryNPU_SDK

APP = edgeguard
APP_SRCS = ./main.c ./edgeguard_postproc.c

CFLAGS = -O2 -I$(CURDIR)
CFLAGS += -DBLE_DEMO_VERSION

ifeq ($(mode),stream)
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
test:
	cc -O2 -Wall -Wextra -Werror -I. edgeguard_postproc.c test/test_postproc.c -lm -o test/test_postproc
	./test/test_postproc
