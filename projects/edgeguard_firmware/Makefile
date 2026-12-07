# EdgeGuard firmware — build with the ColibryNPU SDK runtime.
#
#   make all board=EVBTINY                         # full pipeline (EG_MODE_RUN)
#   make all board=EVBTINY mode=stream             # camera streaming only
#   make all board=EVBTINY mode=calibrate          # one-frame NNPA dump
#   make all board=EVBTINY mode=bgtest             # eg_bg.c unit test on the board CPU
#   make nnpa bitstream=path/to/detector.nnpa      # program model in flash (0x20000)
#   make test                                      # host unit tests (no board)
#
# Set COLIBRY_SDK_PATH if the SDK is not at ~/colibryNPU_SDK.

uart_printf ?= 1
board ?= EVBTINY
mode ?= run

COLIBRY_SDK_PATH ?= $(HOME)/colibryNPU_SDK

APP = edgeguard
APP_SRCS = ./main.c ./edgeguard_postproc.c ./eg_bg.c

CFLAGS = -O2 -I$(CURDIR)
CFLAGS += -DBLE_DEMO_VERSION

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
test:
	cc -O2 -Wall -Wextra -Werror -I. edgeguard_postproc.c test/test_postproc.c -lm -o test/test_postproc
	./test/test_postproc
	cc -O2 -Wall -Wextra -Werror -I. -Itest eg_bg.c test/test_bg.c -o test/test_bg
	./test/test_bg
