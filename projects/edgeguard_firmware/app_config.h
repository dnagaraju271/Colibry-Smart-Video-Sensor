/*
 * EdgeGuard application settings. Change values here, rebuild, reload.
 */
#ifndef EDGEGUARD_APP_CONFIG_H
#define EDGEGUARD_APP_CONFIG_H

/* ---- Run mode ------------------------------------------------------------
 * EG_MODE_STREAM_ONLY : camera -> NNPA input, no inference. Use with
 *                       tools/capture_frames.py to view/save camera frames
 *                       (roadmap step 2, dataset collection).
 * EG_MODE_CALIBRATE   : runs inference on ONE frame, dumps raw NNPA input and
 *                       output over UART, then stops. Feed the log to
 *                       tools/calibrate_ofmap_layout.py (step 3 validation).
 * EG_MODE_RUN         : full pipeline: detect, track, count, LED, BLE.     */
#define EG_MODE_STREAM_ONLY  0
#define EG_MODE_CALIBRATE    1
#define EG_MODE_RUN          2

#ifndef EG_MODE
#define EG_MODE              EG_MODE_RUN
#endif

/* ---- Camera / board ---------------------------------------------------- */
#define EG_VIDEO_FPS               8      /* camera frame rate at boot; the PC can change it at run time
                                             (EG_CMD_SET_FPS, tools/fps_bench.py). fps_bench 2026-12-04:
                                             2..8 fps all 0 skipped/ovf/late, board 7.88 fps at 8, same
                                             with the preview on; brightness held (AE). Was 2: at 4 fps the old
                                             loop cut frames (clocks gated / PLL off during a readout,
                                             1.5 s blocking preview). Now gated only during inference and
                                             cut frames are detected and skipped (EG_FRAME skipped=)   */
#define EG_CAMERA_ONCHIP_MCLK      1
#define EG_BITSTREAM_FLASH_ADDR    0x20000
#define EG_CHIP_VDD_VOLTAGE        0.80
#define EG_HFCLK_FREQUENCY_MHZ     40
#define EG_APB_CLK_DIV             2
#define EG_SPIS_DMA_CHANNEL        3
#define EG_FRAME_PIN_TIMEOUT_MS    1500   /* first frame-start check; then fall back */
#define EG_CALIB_FRAME             8      /* calibrate on this frame (AE settled) */
#define EG_FRAME_TIMEOUT_MS        3000   /* print pipeline state if no frame arrives */

/* ---- Detection / tracking (see eg_config_t) ---------------------------- */
#define EG_SCORE_THRESHOLD         0.50f   /* best on held-out own scenes with EG_CONTAIN_PCT 70 */
#define EG_NMS_IOU_PCT             50
#define EG_CONTAIN_PCT             40     /* suppress nested duplicate boxes. Was 70 (0a2c687), 55 (ea81699).
                                           40: merges the shelf's two boxes (overlap 49-55 % of the
                                           smaller) and scores like 55 on the 111 own scene frames */
#define EG_MIN_BOX_H_PX            12
#define EG_MATCH_IOU_PCT           20
#define EG_MATCH_MAX_DIST_PX       30
#define EG_MIN_HITS                2
#define EG_MAX_MISSED_MS           1500   /* drop a track after 1.5 s unseen (was 3 frames @2 fps)   */
#define EG_SIZE_GATE_X10           20     /* refuse a track match if box HEIGHT changes > 2x; 0 = off.
                                             04707c9 also gated width: that split real walkers */
#define EG_MIN_TRAVEL_PX           30     /* a crossing needs the centre 30 px from the track's birth
                                             point: box flicker on the line never counts (new)  */

/* ---- Static-object filter (laptop, chair, poster ...) ------------------ */
#define EG_STATIC_MS               5000   /* still for 5 s -> static (was 10 frames @2 fps); 0 = off */
#define EG_STATIC_MOVE_PX          3      /* minimum stillness tolerance (px)                     */
#define EG_STATIC_PCT              50     /* tolerance = max(3 px, 50 % of box width), over the
                                             whole still window. ea81699 used 3 px from the first
                                             centre, which a shelf flickering 98<->118 never met  */

/* ---- Virtual counting line --------------------------------------------- */
#define EG_LINE_ORIENT             EG_LINE_VERTICAL   /* people walk left<->right */
#define EG_LINE_POS_PX             80                 /* middle of 160 px width  */
#define EG_LINE_HYSTERESIS_PX      8      /* dead band +/-8 px. History: 6 (ea81699), 15 (04707c9).
                                             Open-room walk 212845: 15 + 2 frames/side counted
                                             6/10 passes, 8 + 1 frame/side 10/10; 10 loses a walk */
#define EG_SIDE_CONFIRM_MS         500    /* time on a side before/after a crossing: 1 frame @2 fps,
                                             2 @4 fps (04707c9 used 2 frames @2 fps = 1 s: lost walks).
                                             Durations above are turned into frames at the current
                                             frame rate (main.c apply_fps), so the tracker behaves
                                             the same in seconds at any fps                          */
#define EG_COUNT_INVERT            1      /* 1: moving to the image LEFT counts as "in". The camera
                                             faces the room, so a person walking left -> right
                                             (their own view) moves right -> left in the image */

/* ---- Output / communication -------------------------------------------- */
#define EG_PRINT_DETECTIONS        1      /* per-frame boxes on UART (debug) */
#define EG_BLE_ENABLE              1
#define EG_BLE_DEMO_ID             0x54AC /* same ID as vendor nRF app       */
#define EG_BLE_HEARTBEAT_MS        10000  /* resend counts every 10 s            */
#define EG_OFMAP_DUMP_BYTES        19200  /* 30*40*16, covers all layouts    */

#endif /* EDGEGUARD_APP_CONFIG_H */
