---
permalink: computervision-workplace-safety/bao-cao-nop-co
title: BAO_CAO_NOP_CO
type: note
---

# Báo Cáo Tổng Kết Đồ Án: VN GateTrack V2 (WREG)

**Hệ thống phát hiện phương tiện, cắt ghép biển số Việt Nam và cổng quyết định chọn lọc theo dòng yếu nhất (Weakest-Row Evidence Gate)**

---

## 1. Mục tiêu & Bài toán
Trong bài toán nhận diện biển số xe giao thông thực tế (ANPR), lỗi nguy hiểm nhất là **xuất nhầm biển số sai** khi một vùng của biển bị lóa sáng, mờ chuyển động hoặc nhiễu (ví dụ biển 2 dòng có 5 số cuối rõ nhưng 1 ký tự ở dòng trên bị lóa, dễ bị grammar sửa nhầm).

**VN GateTrack V2** giải quyết bài toán này bằng kiến trúc **2 bước tách biệt**:
1. **Đề xuất ứng viên (`plate_fusion.py`)**: Kết hợp đa khung hình (`K <= 5`) + Weighted Levenshtein + ngữ pháp biển số Việt Nam (`configs/traffic/vn_plate_templates.yaml`).
2. **Cổng quyết định chọn lọc (`row_evidence_gate.py` — WREG)**: Đánh giá mức độ nhất trí (`E_r`) và lượng bằng chứng trực quan (`S_r`) trên **dòng yếu nhất** (`min_r E_r`, `min_r S_r`), chỉ xuất chuỗi khi `g(x) >= tau`, ngược lại trả `unknown` (abstain) để giữ tỷ lệ sai sót (`selective risk`) ở mức thấp.

---

## 2. Kiến trúc Pipeline
1. **Phát hiện xe & biển số**: `YOLO11n` (`models/yolo11n.pt`) + `PlateYOLO` (`models/plate_best.pt`).
2. **Tiền xử lý & Tách dòng (`app/core/plate_geometry.py`)**:
   - Với biển 2 dòng: tìm thung lũng mực ngang (`split_two_line_with_reliability`), loại bỏ nhiễu viền 10%, ghép thành 1 dải ngang (`build_two_line_strip`), chuẩn hóa chiều cao tối thiểu 48px và thêm viền trắng (`copyMakeBorder`) trước khi đưa vào PaddleOCR.
3. **Hợp nhất & Ngữ pháp (`app/core/plate_fusion.py`)**: Chọn ứng viên tối ưu theo độ tin cậy OCR + khung hình.
4. **Cổng WREG (`app/core/row_evidence_gate.py`)**: Hồi quy logistic L2 chuẩn hóa, hiệu chỉnh ngưỡng `tau` trên tập `calibration` tách biệt hoàn toàn với `fit` và `test` (zero identity leakage).

---

## 3. Kết quả thực nghiệm (Kaggle V3 vs V2)

Báo cáo chi tiết đầy đủ xem tại [`runs/kaggle_wreg_out_v3/FINAL_REPORT.md`](runs/kaggle_wreg_out_v3/FINAL_REPORT.md).

### 3.1. Điểm nổi bật đạt được
- **Tập ảnh thực tế PHM (`natural_phm`, `r=0.05`, `K=1`)**: WREG đạt **71.7% exact-pass recall** với **0.0% selective risk** (tăng từ 34.6% ở V2).
- **Biển 2 dòng (`two_line` burst, `r=0.05`, shared `max-K=5`)**: Exact-pass recall tăng **+5.4 đến +6.5 điểm phần trăm** (từ 12.5%–15.0% lên 19.0%–20.9%) nhờ sửa thuật toán tách dòng và thêm viền trắng cho DBNet.
- **Kháng nhiễu lóa toàn phần tổng hợp (`both_glare`)**: Tỷ lệ xuất chữ sai trên ảnh không đọc được giảm từ **15–20%** (V2) xuống **4–8%** ở `r=0.05` và **0/25 (0.0%)** ở `r=0.02`.

### 3.2. Giới hạn khoa học được ghi nhận trung thực
- Trên tập paired burst V3 (`r=0.05`, 213 clusters), WREG chưa vượt qua baseline `global` (`delta = -0.004484`, khoảng tin cậy 95% chứa 0).
- Ở chế độ `per-budget calibration` với `K=1, 3`, tập calibration còn ít mẫu khiến `K=3` báo `insufficient_calibration` và `K=1, 3` abstain toàn bộ.
- Tập `natural_car` có selective risk `14.1%` (tổng Natural `8.8%` > mục tiêu `5%`).
- **Hướng phát triển tiếp theo (Giai đoạn sau)**: Mở rộng tập `calibration` và giữ cố định tập test paired; fine-tune lại bộ nhận diện OCR chuyên biệt cho biển số Việt Nam (`PlateYOLO` + `PaddleOCR vi/custom`).

---

## 4. Demo & Sản phẩm bàn giao

| Thành phần | Đường dẫn / URL | Mô tả |
|---|---|---|
| **Web Demo tương tác** | `http://127.0.0.1:8088` ([`app/web_demo.py`](app/web_demo.py)) | Xem video demo, kiểm tra 10 biển số thật đạt `CONFIRMED PASS`, upload ảnh test trực tiếp YOLO + Geometry |
| **Video Demo (H.264)** | [`runs/demo/vn_gatetrack_v2_demo.mp4`](runs/demo/vn_gatetrack_v2_demo.mp4) | Video 27.9s (1280x720, 24fps) trình diễn detect xe/biển số + 6 ca WREG PASS khớp 100% GT |
| **Tài liệu kỹ thuật V3** | [`runs/kaggle_wreg_out_v3/FINAL_REPORT.md`](runs/kaggle_wreg_out_v3/FINAL_REPORT.md) | Bảng ablation V2/V3, bootstrap CI, hệ số gate, latency & phân tích lỗi |
| **Bộ test tự động** | `python -m pytest -q` ([`tests/`](tests/)) | 23 unit/integration tests kiểm tra fusion, geometry, selective pass & zero leakage |

### Cách khởi chạy nhanh Web Demo
```powershell
python -m uvicorn app.web_demo:app --host 127.0.0.1 --port 8088
```
Sau đó mở trình duyệt tại `http://127.0.0.1:8088`.