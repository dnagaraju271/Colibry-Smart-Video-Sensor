/* Host harness: run the firmware's eg_detect on dumped NNPA output bytes (HWC dense, 30x40x5). */
#include <stdio.h>
#include <stdlib.h>
#include "edgeguard_postproc.h"
int main(int argc, char **argv) {
  eg_config_t cfg; eg_state_t st; uint8_t buf[EG_GRID_H * EG_GRID_W * 5]; int f = 0, i;
  FILE *in = fopen(argv[1], "rb");
  eg_default_config(&cfg);
  cfg.out_scale = (float)atof(argv[2]); cfg.out_zero_point = 128; cfg.layout = EG_LAYOUT_HWC;
  cfg.score_threshold = (float)atof(argv[3]); cfg.nms_iou_pct = (uint8_t)atoi(argv[4]);
  cfg.contain_pct = (uint8_t)atoi(argv[5]); cfg.min_box_h_px = 12;
  eg_init(&st, &cfg);
  while (fread(buf, 1, sizeof buf, in) == sizeof buf) {
    eg_detect(&st, buf);
    for (i = 0; i < st.n_dets; i++)
      printf("%d %d %d %d %d %d\n", f, st.dets[i].x0, st.dets[i].y0, st.dets[i].x1, st.dets[i].y1, st.dets[i].score);
    f++;
  }
  return 0;
}
