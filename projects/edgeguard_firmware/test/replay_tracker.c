/*
 * Replay logged detection boxes through the firmware tracker
 * (edgeguard_postproc.c, unchanged: eg_track), the way main.c calls it after
 * the background gate. Used by tools/tune_tracker.py.
 *
 *   replay_tracker key=value ... < frames.txt
 *
 * Input, one frame per line (frames in order; gaps are written by the caller
 * as empty frames, like EG_SKIP frames on the board):
 *   <frame> <hold 0|1> <n> x0 y0 x1 y1 score_pct ...
 * Output: one line per frame with a crossing: <frame> <in> <out>
 *
 * Keys (defaults = eg_default_config + main.c): score (pct, boxes below are
 * dropped), hyst, side_confirm, min_travel, match_dist, match_iou, min_hits,
 * max_missed, static_frames, static_px, static_pct, size_gate, moved, line, invert.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "edgeguard_postproc.h"

int main(int argc, char **argv) {
  static eg_state_t st;
  eg_config_t cfg;
  int score_pct = 50, i;
  char line[8192];
  unsigned prev_in = 0, prev_out = 0;

  eg_default_config(&cfg);
  cfg.score_threshold = 0.5f;
  cfg.contain_pct = 70;
  cfg.match_iou_pct = 20;
  cfg.match_max_dist_px = 30;
  cfg.min_hits = 2;
  cfg.max_missed = 3;
  cfg.size_gate_x10 = 20;
  cfg.static_frames = 10;
  cfg.static_move_px = 3;
  cfg.static_pct = 50;
  cfg.side_confirm = 1;
  cfg.min_travel_px = 30;
  cfg.moved_px = 24;
  cfg.line_pos_px = 80;
  cfg.line_hysteresis_px = 8;
  for (i = 1; i < argc; i++) {
    char *eq = strchr(argv[i], '=');
    int v;
    if (!eq) { fprintf(stderr, "bad arg %s\n", argv[i]); return 2; }
    *eq = 0;
    v = atoi(eq + 1);
    if (!strcmp(argv[i], "score")) score_pct = v;
    else if (!strcmp(argv[i], "hyst")) cfg.line_hysteresis_px = (int16_t)v;
    else if (!strcmp(argv[i], "side_confirm")) cfg.side_confirm = (uint8_t)v;
    else if (!strcmp(argv[i], "min_travel")) cfg.min_travel_px = (int16_t)v;
    else if (!strcmp(argv[i], "match_dist")) cfg.match_max_dist_px = (int16_t)v;
    else if (!strcmp(argv[i], "match_iou")) cfg.match_iou_pct = (uint8_t)v;
    else if (!strcmp(argv[i], "min_hits")) cfg.min_hits = (uint8_t)v;
    else if (!strcmp(argv[i], "max_missed")) cfg.max_missed = (uint8_t)v;
    else if (!strcmp(argv[i], "static_frames")) cfg.static_frames = (uint8_t)v;
    else if (!strcmp(argv[i], "static_px")) cfg.static_move_px = (uint8_t)v;
    else if (!strcmp(argv[i], "static_pct")) cfg.static_pct = (uint8_t)v;
    else if (!strcmp(argv[i], "size_gate")) cfg.size_gate_x10 = (uint8_t)v;
    else if (!strcmp(argv[i], "moved")) cfg.moved_px = (int16_t)v;
    else if (!strcmp(argv[i], "line")) cfg.line_pos_px = (int16_t)v;
    else if (!strcmp(argv[i], "invert")) cfg.invert_direction = (uint8_t)v;
    else { fprintf(stderr, "unknown key %s\n", argv[i]); return 2; }
  }
  memset(&st, 0, sizeof(st));
  eg_init(&st, &cfg);

  while (fgets(line, sizeof(line), stdin)) {
    char *p = line, *end;
    long frame = strtol(p, &end, 10), hold, n, k;
    if (end == p) continue;
    p = end; hold = strtol(p, &p, 10); n = strtol(p, &p, 10);
    st.n_dets = 0;
    for (k = 0; k < n; k++) {
      long x0 = strtol(p, &p, 10), y0 = strtol(p, &p, 10), x1 = strtol(p, &p, 10), y1 = strtol(p, &p, 10);
      long sc = strtol(p, &p, 10);
      if (sc < score_pct || st.n_dets >= EG_MAX_DETECTIONS) continue;
      st.dets[st.n_dets].x0 = (int16_t)x0; st.dets[st.n_dets].y0 = (int16_t)y0;
      st.dets[st.n_dets].x1 = (int16_t)x1; st.dets[st.n_dets].y1 = (int16_t)y1;
      st.dets[st.n_dets].score = (uint8_t)((sc * 255 + 50) / 100);
      st.n_dets++;
    }
    st.no_new_tracks = (uint8_t)(hold != 0);
    eg_track(&st);
    st.no_new_tracks = 0;
    if (st.count_in != prev_in || st.count_out != prev_out) {
      printf("%ld %u %u\n", frame, (unsigned)st.count_in, (unsigned)st.count_out);
      prev_in = st.count_in; prev_out = st.count_out;
    }
  }
  return 0;
}
