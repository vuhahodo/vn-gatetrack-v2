---
title: 2026-11-28 VN GateTrack WREG Pre-Kaggle Review
type: chat_session
permalink: computervision-workplace-safety/sessions/2026-11-28-vn-gate-track-wreg-pre-kaggle-review
importance: 0.7
decay_score: 1
consolidated: false
created_at: '2026-11-28'
tags:
- VN GateTrack
- WREG
- Kaggle
- code review
---

# VN GateTrack WREG pre-Kaggle review

- Static review of PaddleOCR adapter, ANPR, plate geometry/fusion, WREG features, manifest/cache/fit/evaluation, Kaggle bundle and notebook. No P0/P1 blocker confirmed; verdict: APPROVED for the benchmark run.
- P2: lower-budget K=1/3 test results reuse an artifact calibrated at the inferred max K; treat them as transfer results or fit/calibrate per K before claiming risk-target calibration at each budget.
- P2: natural source rows set `readable_by_human=true` without an independent readability audit; unreadable-rate results mostly represent the scheduled synthetic negative controls.
- P2: Kaggle Topkek path discovery widens above the dataset and selects the first `cropped` directory, so assert selected paths/counts or scope lookup to the dataset.
- P2: OCR dependency installs are unpinned; the notebook prints versions and has a real PaddleOCR smoke call, but the benchmark was not run on Kaggle in this review.
- `python -m pytest -q` was not rerun (reported as 23 passing). GitNexus had no index for this checkout; live code was checked with Serena.
