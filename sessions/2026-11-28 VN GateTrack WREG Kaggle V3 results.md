---
title: 2026-11-28 VN GateTrack WREG Kaggle V3 results
type: chat_session
permalink: computervision-workplace-safety/sessions/2026-11-28-vn-gate-track-wreg-kaggle-v3-results
importance: 0.9
decay_score: 1
consolidated: false
created_at: '2026-11-28'
tags:
- VN GateTrack
- WREG
- Kaggle
- evaluation
---

# VN GateTrack WREG Kaggle V3 results

- Kaggle kernel dophucvuha/wreg-v2-vn-license-plate-benchmark completed; outputs downloaded to runs/kaggle_wreg_out_v3/.
- Full comparison and recommendations saved in runs/kaggle_wreg_out_v3/FINAL_REPORT.md.
- WREG two-line exact-pass recall at shared r=0.05 gate rose by 5.4–6.5 pp in the expanded V3 burst test, but test caps changed. Synthetic both_glare false emissions fell to 4–8% at r=0.05, not zero.
- V3 paired recall shows no positive WREG gain over global/no-row. Shared r=0.05 gate misses target at K=1/3; per-budget WREG accepts none at K=1/3 (K=3 insufficient_calibration). Natural overall WREG risk is 8.8%, above target.
- Adjust claim: preprocessing/synthetic improvements are preliminary; WREG incremental selective-risk benefit is unproven. No source code changed; tests were not rerun.
- relates_to [[2026-11-28 VN GateTrack WREG Pre-Kaggle Review]]
- relates_to [[2026-11-28 VN GateTrack WREG v3 targeted review]]
- relates_to [[FINAL_REPORT]]