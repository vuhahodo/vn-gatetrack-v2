---
permalink: computervision-workplace-safety/readme
title: README
type: note
---

# VN GateTrack V2 (WREG)

Hệ thống phát hiện phương tiện, cắt ghép biển số Việt Nam, theo dõi vi phạm giao thông (quá tốc độ, sai làn, vượt vạch) và cổng quyết định chọn lọc theo bằng chứng dòng yếu nhất (**Weakest-Row Evidence Gate — WREG**).

## Cấu trúc thư mục
- `app/` — Core pipeline (`core/`), PyQt5 desktop GUI (`gui/`), và Web Demo FastAPI (`web_demo.py`).
- `configs/` — Cấu hình camera, làn đường, ngưỡng WREG và template biển số Việt Nam (`vn_plate_templates.yaml`).
- `models/` — Weights suy luận (`yolo11n.pt`, `plate_best_v2.pt`, `vn_plate_rec/`).
- `scripts/` — Script train, benchmark (`benchmark_wreg_v4.py`), tạo video demo (`build_narrated_demo.py`) và hiệu chuẩn homography.
- `eval/` & `tests/` — Đánh giá selective risk / AURC và bộ 23 kiểm thử tự động.
- `runs/` — Kết quả benchmark (`kaggle_wreg_out_v3/`, `v4_eval/`) và video demo (`demo/`).
- `BAO_CAO_NOP_CO.md` — Báo cáo tổng kết đồ án.

## Chạy nhanh Web Demo & Tests
```powershell
python -m uvicorn app.web_demo:app --host 127.0.0.1 --port 8088
python -m pytest -q
```