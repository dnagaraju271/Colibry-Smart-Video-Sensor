/* Tracker values from tools/tune_tracker.py (2026-12-17), opt-in only:
 *   make all board=EVBTINY lp=5 fast=1 tracker=tuned ...
 * The default build (app_config.h) is unchanged.
 *
 * Replay of 8 recorded walk sessions through the firmware tracker
 * (test/replay_tracker.c), 576 grid points, scored per test phase:
 *                     phases ok   walks ok   count error   false counts
 *   app_config.h       39/61       11/31        35              3
 *   these values       40/61       11/31        31              2
 * No grid point reaches zero false counts. The gain is marginal: most missed
 * walks have no detections to track. The logs are from the edgeguard_v2
 * detector at 2-8 fps, before aidge_v1 (half the false boxes). Re-run
 * tune_tracker.py on new aidge_v1 walk logs before adopting these.
 * lp5_fast still uses its relaxed values (EG_LP_FAST_*) during the wake window. */
#ifndef EDGEGUARD_TRACKER_TUNED_H
#define EDGEGUARD_TRACKER_TUNED_H
#define EG_SCORE_THRESHOLD         0.55f  /* default 0.50 */
#define EG_LINE_HYSTERESIS_PX      12     /* default 8    */
#define EG_SIDE_CONFIRM_MS         750    /* default 500  */
#define EG_MIN_TRAVEL_PX           20     /* default 30   */
#define EG_MATCH_MAX_DIST_PX       30     /* default 30   */
#endif
