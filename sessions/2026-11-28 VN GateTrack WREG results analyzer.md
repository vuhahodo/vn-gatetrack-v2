---
title: 2026-11-28 VN GateTrack WREG results analyzer
type: chat_session
permalink: computervision-workplace-safety/sessions/2026-11-28-vn-gate-track-wreg-results-analyzer
importance: 0.8
decay_score: 1
consolidated: false
created_at: '2026-11-28'
tags:
- VN GateTrack
- WREG
- analysis script
---

# VN GateTrack WREG results analyzer

- Added scripts/analyze_kaggle_results.py to summarize metrics JSON for V2 alone or V2/V3, with ablation, layout, condition, both_glare unreadable emissions, OCR latency deltas, and optional per-budget r=0.05 CSV.
- Generated runs/kaggle_wreg_out_v2/SUMMARY_CHECK.md and runs/kaggle_wreg_out_v3/SUMMARY_COMPARE.md; both CLI modes completed successfully.
- Ran python -m pytest -q: 23 passed in 21.76s.
- Retried Kaggle kernel status with KAGGLE_CONFIG_DIR=D:\Change_C_to_D\Downloads; kernel is COMPLETE.
- relates_to [[2026-11-28 VN GateTrack WREG Kaggle V3 results]]
- relates_to [[FINAL_REPORT]]