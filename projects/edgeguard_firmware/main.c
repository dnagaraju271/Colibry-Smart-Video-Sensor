/*
 * EdgeGuard — person detection, tracking and line counting on ColibryNPU
 * (Colibry Tiny Evalboard + PAG7920LT camera + nRF52832 BLE).
 *
 * Firmware flow (ASYGN Phase 2 mission book, section 8):
 *   1. Acquisition + inference : camera -> CAMIF -> ISP -> NNPA input, NNPA runs
 *   2. Filtering               : confidence threshold + NMS          (RISC-V)
 *   3. Tracking                : unique ID per person                (RISC-V)
 *   4. Counting                : virtual line crossings, both ways   (RISC-V)
 *   5. Communication           : UART log, USER LED blink, BLE beacon
 *
 * The camera/NNPA/BLE sequence follows the SDK example 40_video_numbers_ble,
 * which is the vendor's known-working camera -> NNPA -> BLE path. The PC image
 * streaming handshake (SCU_CORE_MSG_0) is kept so the vendor script
 * stream_img_spi.py and tools/capture_frames.py work with this firmware.
 */
#include <stdio.h>
#include "chip.h"
#include "colibry_drivers.h"
#include "colibry_board.hpp"

#include "app_config.h"
#include "edgeguard_postproc.h"
#include "model_params.h"

/* SCU_CORE_MSG_0 handshake values (must match the PC streaming scripts) */
enum app_messages {MSG_NO_STREAMING = 0,
                   MSG_READ_REGISTER = 3,
                   MSG_WAIT_IMAGE_READY = 5,
                   MSG_IMAGE_READY_FOR_DL = 10};

extern const int __sram_user_start;
extern const int __sram_buffer_size;
const int sram_buffers_size = (int)&__sram_buffer_size;

volatile uint8_t image_received = 0;
volatile uint8_t nnpa_inference_done = 0;
volatile uint8_t camera_img_start_dio = CAM_PDWN_IRQ_DIO;

ColibryBoard colibryBoard;
static eg_state_t eg;

/////////////////////////////////////////////////////////////////////////////
//  IRQ handlers
/////////////////////////////////////////////////////////////////////////////
irq_handler_t dma_irq_handler(void) {
  if (DMA_reg->dma_int_status.word & (1 << EG_SPIS_DMA_CHANNEL)) {
    DMA_reg->dma_int_clear.word = (1 << EG_SPIS_DMA_CHANNEL);
    spis_burst_finalize();
  }
}

irq_handler_t i2cm_irq_handler(void) {
}

irq_handler_t nnpa_irq_handler(void) {
  if (NNPA_reg->nnpa_int_status.fields.evt_data_loaded) {
    image_received = 1;
    NNPA_reg->nnpa_int_clear.word = EVT_DATA_LOADED_MASK;
  }
  else if (NNPA_reg->nnpa_int_status.fields.evt_exec_end) {
    nnpa_inference_done = 1;
    NNPA_reg->nnpa_int_clear.word = EVT_EXEC_END_MASK;
  }
}

irq_handler_t port_irq_handler() {
}

/////////////////////////////////////////////////////////////////////////////
//  Helpers
/////////////////////////////////////////////////////////////////////////////
#if EG_MODE == EG_MODE_CALIBRATE
static volatile uint8_t *nnpa_input_ptr(void) {
  return (volatile uint8_t *)(NNPAMEM_BASE_ADDR +
                              NNPA_NBYTE_PER_MEM_WORD * NNPA_reg->input_start_maddr.word);
}

#endif

static volatile uint8_t *nnpa_output_ptr(void) {
  return (volatile uint8_t *)(NNPAMEM_BASE_ADDR +
                              NNPA_NBYTE_PER_MEM_WORD * NNPA_reg->ofmap_start_maddr.word);
}

static void print_nnpa_info(void) {
  printf("EG_NNPA model_size=%u input_size=%u data_size=%u ifmap=0x%08x ofmap=0x%08x "
         "input_addr=%u output_addr=%u\n",
         NNPA_reg->rd_model_size.word, NNPA_reg->rd_input_size.word,
         NNPA_reg->rd_data_size.word, NNPA_reg->rd_ifmap_size.word,
         NNPA_reg->rd_ofmap_size.word, NNPA_reg->input_start_maddr.word,
         NNPA_reg->ofmap_start_maddr.word);
}

#if EG_MODE == EG_MODE_CALIBRATE
/* Hex dump in a format parsed by tools/calibrate_ofmap_layout.py */
static void hex_dump(const char *tag, volatile const uint8_t *p, uint32_t n) {
  uint32_t i;
  printf("%s_BEGIN %u\n", tag, (unsigned)n);
  for (i = 0; i < n; i++) {
    printf("%02x", p[i]);
    if ((i & 63) == 63) { printf("\n"); printf_flush(); }
  }
  printf("\n%s_END\n", tag);
  printf_flush();
}
#endif

static void ble_send_counts(void) {
#if EG_BLE_ENABLE
  static uint8_t seq = 0;
  uint32_t in = eg.count_in, out = eg.count_out;
  /* 8 payload bytes (nRF app maximum): id(2) seq(1) in(2) out(2) visible(1) */
  colibryBoard.spim0_tx_buff[0] = APP_SPI_RF_BRIDGE_OPCODE;
  colibryBoard.spim0_tx_buff[1] = EG_BLE_DEMO_ID & 0xFF;
  colibryBoard.spim0_tx_buff[2] = (EG_BLE_DEMO_ID >> 8) & 0xFF;
  colibryBoard.spim0_tx_buff[3] = seq++;
  colibryBoard.spim0_tx_buff[4] = in & 0xFF;
  colibryBoard.spim0_tx_buff[5] = (in >> 8) & 0xFF;
  colibryBoard.spim0_tx_buff[6] = out & 0xFF;
  colibryBoard.spim0_tx_buff[7] = (out >> 8) & 0xFF;
  colibryBoard.spim0_tx_buff[8] = eg_visible_people(&eg);
  colibryBoard.spim0_exchange(9);
#endif
}

static void __attribute__((unused)) postprocess_and_report(void) {
  static uint32_t frames_since_ble = 0;
  static uint8_t led_on = 0;
  uint8_t crossed, i;

  NNPA_reg->nnpa_control.fields.cpu_mem_access = 1;
  crossed = eg_process_frame(&eg, nnpa_output_ptr());

  /* USER LED: on for one frame after each counted crossing (step 4 check) */
  if (led_on) { USER_LED_OFF(); led_on = 0; }
  if (crossed) { USER_LED_ON(); led_on = 1; }

#if EG_PRINT_DETECTIONS
  printf("F %u dets=%u visible=%u in=%u out=%u total=%u\n",
         (unsigned)eg.frame_index, eg.n_dets, eg_visible_people(&eg),
         (unsigned)eg.count_in, (unsigned)eg.count_out,
         (unsigned)(eg.count_in + eg.count_out));
  for (i = 0; i < eg.n_dets; i++) {
    printf("  box %u: x=%d..%d y=%d..%d score=%u%%\n", i,
           eg.dets[i].x0, eg.dets[i].x1, eg.dets[i].y0, eg.dets[i].y1,
           (unsigned)(eg.dets[i].score * 100 / 255));
  }
#else
  (void)i;
#endif
  if (crossed) {
    printf("CROSSING +%u -> in=%u out=%u\n", crossed,
           (unsigned)eg.count_in, (unsigned)eg.count_out);
  }

  frames_since_ble++;
  if (crossed || frames_since_ble >= EG_BLE_HEARTBEAT_FRAMES) {
    ble_send_counts();
    frames_since_ble = 0;
  }
  printf_flush();
}

/////////////////////////////////////////////////////////////////////////////
//  Main
/////////////////////////////////////////////////////////////////////////////
int main() {
  enum {WAIT_IMG_START, RECEIVING_IMG, RUN_INFERENCE, POST_PROC} main_state;
  uint32_t nb_sram_buffers_used;
  board_init_cfg_t board_init_cfg;
  eg_config_t cfg;

  COLIBRY_DRIVERS_INIT();

  board_init_cfg.vdd_setting = EG_CHIP_VDD_VOLTAGE;
  board_init_cfg.hfclk_freq_mhz = EG_HFCLK_FREQUENCY_MHZ;
  board_init_cfg.apb_clk_fdiv = EG_APB_CLK_DIV;
  board_init_cfg.nnpa_clk_fdiv = 1;
  board_init_cfg.spis_enable = 1;        // needed for PC image streaming
  board_init_cfg.spim_rf_enable = 1;     // SPI link to the nRF52832 (BLE)
  board_init_cfg.spim_acc_enable = 0;
  board_init_cfg.spis_dma_channel = EG_SPIS_DMA_CHANNEL;
  board_init_cfg.spim0_csn_margin = 300;
  colibryBoard.global_init(board_init_cfg);

  colibrySCU->regmap->scu_core_msg_0.word = MSG_NO_STREAMING;

  // nRF: disable its low-frequency clock output (saves power)
  colibryBoard.spim0_tx_buff[0] = APP_SPI_LFCLK_DIS_OPCODE;
  colibryBoard.spim0_exchange(1);

  // Load the model (.nnpa) from external flash into the NNPA
  colibryBoard.copy_bitstream_to_mem(EG_BITSTREAM_FLASH_ADDR, NNPAMEM_BASE_ADDR);
  if (colibryBoard.check_nnpa_bitstream())
    exit(1);
  colibryBoard.nnpa_allocate_buffers();
  print_nnpa_info();

  // Post-processing setup
  eg_default_config(&cfg);
  cfg.out_scale = EG_OUT_SCALE;
  cfg.out_zero_point = EG_OUT_ZERO_POINT;
  cfg.layout = EG_OFMAP_LAYOUT;
  cfg.score_threshold = EG_SCORE_THRESHOLD;
  cfg.nms_iou_pct = EG_NMS_IOU_PCT;
  cfg.contain_pct = EG_CONTAIN_PCT;
  cfg.min_box_h_px = EG_MIN_BOX_H_PX;
  cfg.match_iou_pct = EG_MATCH_IOU_PCT;
  cfg.match_max_dist_px = EG_MATCH_MAX_DIST_PX;
  cfg.min_hits = EG_MIN_HITS;
  cfg.max_missed = EG_MAX_MISSED;
  cfg.line_orient = EG_LINE_ORIENT;
  cfg.line_pos_px = EG_LINE_POS_PX;
  cfg.line_hysteresis_px = EG_LINE_HYSTERESIS_PX;
  eg_init(&eg, &cfg);

  // Power optimisation (same as vendor example). The external flash is no
  // longer needed once the model is in NNPA memory.
  colibryPORT->regmap->port_lfxo_cfg.word = LFXO_MODE_OFF;
  colibryBoard.extflash_power_disable();
  colibryBoard.configure_lowpower_io();
  colibrySCU->regmap->scu_periph_clk_en.word = SCU_APB_CLK_EN_MASK | SCU_DMA_CLK_EN_MASK |
    SCU_UART_CLK_EN_MASK | SCU_CAMIF_CLK_EN_MASK | SCU_ISP_CLK_EN_MASK | SCU_DBGM_CLK_EN_MASK |
    SCU_NNPA_CLK_EN_MASK | SCU_PORT_CLK_EN_MASK | SCU_SPIS_CLK_EN_MASK | SCU_SPIM0_CLK_EN_MASK;
  nb_sram_buffers_used = ((uint32_t) &__sram_user_start - 0x10000000) / sram_buffers_size + 1;
  colibrySCU->regmap->sram_cuts_pd_ctrl.word = (uint32_t) ~((1 << nb_sram_buffers_used) - 1);

  USER_LED_ON(); colibrySCU->delay_ms(200); USER_LED_OFF();

  // Camera. Earlier project tests found the sensor rail must be enabled
  // explicitly on this board before camera_init().
  colibryBoard.sensors_power_enable();
  colibrySCU->delay_ms(5);
  colibryBoard.camera_init(EG_IMG_W, EG_IMG_H, EG_CAMERA_ONCHIP_MCLK, EG_VIDEO_FPS);

  NNPA_reg->nnpa_int_en.word = EVT_EXEC_END_MASK | EVT_DATA_LOADED_MASK;
  if (colibryBoard.camera_model == HM0360 || colibryBoard.camera_model == EIS316 ||
      colibryBoard.camera_model == PAG7920LT)
    camera_img_start_dio = CAM_PDWN_IRQ_DIO;
  else
    camera_img_start_dio = CAM_VSYNC_DIO;
  colibryPORT->dio_cfg_in_pd(camera_img_start_dio);

#if EG_BLE_ENABLE
  colibryBoard.spim0_tx_buff[0] = APP_SPI_ADV_START_OPCODE;
  colibryBoard.spim0_exchange(1);
#endif

  colibrySCU->delay_ms(100);
  USER_LED_ON(); colibrySCU->delay_ms(200); USER_LED_OFF();

  printf("--------------------------------------------\n");
  printf("EdgeGuard person counter (mode %d, %d fps)\n", EG_MODE, EG_VIDEO_FPS);
  printf("model=%s line=%s@%dpx\n", EG_MODEL_NAME,
         EG_LINE_ORIENT == EG_LINE_VERTICAL ? "vertical" : "horizontal", EG_LINE_POS_PX);
#if !EG_MODEL_PARAMS_GENERATED
  printf("WARNING: model_params.h is a placeholder; run tools/gen_model_params.py\n");
#endif
  printf("--------------------------------------------\n");
  printf_flush();

  main_state = WAIT_IMG_START;
  colibryBoard.startVideoMode(EG_VIDEO_FPS);

  while (1) {
    if (main_state == WAIT_IMG_START) {
      // Sleep until the camera signals frame start
      colibryPORT->dio_int_clear(camera_img_start_dio);
      colibryPORT->dio_int_rise_en_set(camera_img_start_dio);
      while (colibryPORT->dio_in_val_get(camera_img_start_dio) == 0) {
        colibryBoard.enter_low_power(LOW_POWER_CLOCK_OFF_MODE);
      }
      colibryPORT->dio_int_rise_en_clear(camera_img_start_dio);
      CAMERA_API_CALL(colibryBoard.camera_model, clearFrameStartIrq());
      main_state = RECEIVING_IMG;
    }
    else if (main_state == RECEIVING_IMG) {
      // The ISP streams the frame into the NNPA input buffer
      while (image_received == 0) {
        colibryBoard.enter_low_power(LOW_POWER_CLOCK_SLOW_MODE);
      }
      image_received = 0;

      // PC streaming handshake (tools/capture_frames.py)
      while (colibrySCU->regmap->scu_core_msg_0.word == MSG_READ_REGISTER) {
        colibrySCU->delay_ms(10);
      }
      if (colibrySCU->regmap->scu_core_msg_0.word == MSG_WAIT_IMAGE_READY) {
        NNPA_reg->nnpa_control.fields.cpu_mem_access = 1;
        colibrySCU->regmap->scu_core_msg_0.word = MSG_IMAGE_READY_FOR_DL;
      }
      while (colibrySCU->regmap->scu_core_msg_0.word == MSG_IMAGE_READY_FOR_DL) {
        colibrySCU->delay_ms(5);
      }

#if EG_MODE == EG_MODE_STREAM_ONLY
      NNPA_reg->nnpa_control.fields.cpu_mem_access = 0;
      main_state = WAIT_IMG_START;
#else
      main_state = RUN_INFERENCE;
#endif
    }
    else if (main_state == RUN_INFERENCE) {
      colibrySCU->regmap->scu_periph_clk_en.fields.scu_camif_clk_en = 0;
      colibrySCU->regmap->scu_periph_clk_en.fields.scu_isp_clk_en = 0;
      NNPA_reg->nnpa_control.fields.cpu_mem_access = 0;
      NNPA_reg->nnpa_trig_control.word = RUN_START_MASK;
      while (nnpa_inference_done == 0) {
        colibryBoard.enter_low_power(LOW_POWER_INFERENCE_MODE);
      }
      nnpa_inference_done = 0;
      main_state = POST_PROC;
    }
    else if (main_state == POST_PROC) {
#if EG_MODE == EG_MODE_CALIBRATE
      NNPA_reg->nnpa_control.fields.cpu_mem_access = 1;
      print_nnpa_info();
      hex_dump("EG_INPUT", nnpa_input_ptr(),
               NNPA_reg->rd_input_size.word * NNPA_NBYTE_PER_MEM_WORD);
      hex_dump("EG_OFMAP", nnpa_output_ptr(), EG_OFMAP_DUMP_BYTES);
      printf("EG_CALIBRATION_DONE\n");
      printf_flush();
      while (1) {
        colibryBoard.enter_low_power(LOW_POWER_CLOCK_OFF_MODE);
      }
#else
      postprocess_and_report();
#endif
      NNPA_reg->nnpa_control.fields.cpu_mem_access = 0;
      colibrySCU->regmap->scu_periph_clk_en.fields.scu_camif_clk_en = 1;
      colibrySCU->regmap->scu_periph_clk_en.fields.scu_isp_clk_en = 1;
      main_state = WAIT_IMG_START;
    }
  }
}
