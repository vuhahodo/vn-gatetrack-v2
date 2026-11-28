---
permalink: computervision-workplace-safety/runs/v4-eval/final-report-v4
title: FINAL_REPORT_V4
type: note
---

# Kết quả WREG V4

Benchmark sử dụng test tái tạo từ công thức Kaggle V3, seed 42. Số mẫu theo split, layout và điều kiện được đối chiếu với thống kê V3. Thiếu manifest gốc để xác thực từng ID độc lập. Các dòng V3 và thứ tự của chúng được giữ nguyên để bảo toàn chuỗi ngẫu nhiên của burst. Chỉ bổ sung dữ liệu calibration và fit từ tập đầy đủ.

OCR accuracy đo exact match của ảnh tự nhiên trước fusion và gate.

- YOLO11s đạt mAP50 93.54% và mAP50–95 59.66% trên test detector.
- OCR đạt 67.06% exact match validation tại epoch 16/20 trên 595 ảnh.
- burst có 4,490 tracks, gồm 2,741 fit, 1,501 calibration và 248 test.
- burst_r02, K=1, WREG recall 9.42%, risk 12.50%, trạng thái ok, chấp nhận 119 mẫu calibration.
- burst_r02, K=3, WREG recall 9.42%, risk 0.00%, trạng thái ok, chấp nhận 119 mẫu calibration.
- burst_r02, K=5, WREG recall 9.42%, risk 0.00%, trạng thái ok, chấp nhận 119 mẫu calibration.
- burst_r05, K=1, WREG recall 39.01%, risk 40.82%, trạng thái ok, chấp nhận 442 mẫu calibration.
- burst_r05, K=3, WREG recall 34.53%, risk 6.10%, trạng thái ok, chấp nhận 442 mẫu calibration.
- burst_r05, K=5, WREG recall 34.53%, risk 3.75%, trạng thái ok, chấp nhận 442 mẫu calibration.
- burst_r05_k1, K=1, WREG recall 0.00%, risk NA, trạng thái insufficient_calibration, chấp nhận 0 mẫu calibration.
- burst_r05_k3, K=3, WREG recall 30.04%, risk 6.94%, trạng thái ok, chấp nhận 352 mẫu calibration.
- burst_r05_k5, K=5, WREG recall 34.53%, risk 3.75%, trạng thái ok, chấp nhận 442 mẫu calibration.
- natural có 5,965 tracks, gồm 3,664 fit, 2,001 calibration và 300 test.
- OCR accuracy trên natural test đạt 67.67%.
- Số lỗi thay ký tự OCR trên natural test gồm 0→D (0), D→0 (0), 6→8 (8), 8→6 (3).
- natural_r05, K=1, WREG recall 0.33%, risk 0.00%, trạng thái ok, chấp nhận 13 mẫu calibration.
- Natural car WREG tại K=1 đạt recall 0.00% và risk NA trên 174 tracks. Kết quả V3 tương ứng là 31,6% recall và 14,1% risk.

## Kết luận

- Chạy YOLO11s trên RTX 4060 Laptop 8 GB với CUDA, kích thước 960, batch 8 và AMP. Giữ checkpoint tốt nhất sau một epoch đầy đủ trên 6.604 ảnh train và đo trên 837 ảnh test. Tách ảnh trùng byte trước khi train.
- Với calibration riêng ở mục tiêu 5%, burst K=3 chuyển từ `insufficient_calibration` sang `ok` và chấp nhận 352 mẫu calibration. Risk test 6,94% vẫn vượt mục tiêu 5%. K=1 tiếp tục abstain. K=5 đạt 34,53% recall và 3,75% risk, so với 19,28% và 2,27% ở V3.
- Natural WREG chấp nhận đúng 1/300 tracks test, trong đó natural_car có 0/174. Do không có lượt natural_car được chấp nhận, risk nhóm này không đo được. Global đạt 57,00% recall và 7,07% risk trên toàn bộ natural test. Kết quả chưa đạt mục tiêu giảm risk với độ bao phủ hữu ích trên natural.
- PARSeq-Tiny được fine-tune batch 64, AMP FP16 trong 20 epoch. Cặp 6/8 còn 11 lỗi thay ký tự trên natural test. Thiếu dự đoán OCR theo từng ảnh từ V3 để đối chiếu trực tiếp số lỗi ký tự.
- `python -m pytest -q -rs` trả về 23 passed. Adapter PARSeq đã được kiểm tra với ảnh thật trên CPU và CUDA.