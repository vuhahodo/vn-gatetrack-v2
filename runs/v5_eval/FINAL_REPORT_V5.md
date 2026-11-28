# Kết quả WREG V5

Benchmark sử dụng test tái tạo từ công thức Kaggle V3, seed 42. Số mẫu theo split, layout và điều kiện được đối chiếu với thống kê V3. Thiếu manifest gốc để xác thực từng ID độc lập. Các dòng V3 và thứ tự của chúng được giữ nguyên để bảo toàn chuỗi ngẫu nhiên của burst. Chỉ bổ sung dữ liệu calibration và fit từ tập đầy đủ.

OCR accuracy đo exact match của ảnh tự nhiên trước fusion và gate.

- YOLO11s đạt mAP50 99.40% và mAP50–95 71.99% trên test detector.
- OCR parseq dùng 34,615 ảnh train.
- OCR đạt 95.98% exact match validation tại epoch 26/35 trên 6,341 ảnh.
- burst có 4,490 tracks, gồm 2,741 fit, 1,501 calibration và 248 test.
- burst_r02, K=1, WREG recall 36.32%, risk 32.50%, trạng thái ok, chấp nhận 382 mẫu calibration.
- burst_r02, K=3, WREG recall 34.08%, risk 6.17%, trạng thái ok, chấp nhận 382 mẫu calibration.
- burst_r02, K=5, WREG recall 32.29%, risk 2.70%, trạng thái ok, chấp nhận 382 mẫu calibration.
- burst_r05, K=1, WREG recall 43.95%, risk 39.51%, trạng thái ok, chấp nhận 503 mẫu calibration.
- burst_r05, K=3, WREG recall 41.70%, risk 7.00%, trạng thái ok, chấp nhận 503 mẫu calibration.
- burst_r05, K=5, WREG recall 39.01%, risk 3.33%, trạng thái ok, chấp nhận 503 mẫu calibration.
- burst_r05_k1, K=1, WREG recall 5.38%, risk 0.00%, trạng thái ok, chấp nhận 83 mẫu calibration.
- burst_r05_k3, K=3, WREG recall 41.26%, risk 6.12%, trạng thái ok, chấp nhận 512 mẫu calibration.
- burst_r05_k5, K=5, WREG recall 39.01%, risk 3.33%, trạng thái ok, chấp nhận 503 mẫu calibration.
- natural có 5,965 tracks, gồm 3,664 fit, 2,001 calibration và 300 test.
- OCR accuracy trên natural test đạt 77.00%.
- Số lỗi thay ký tự OCR trên natural test gồm 0→D (0), D→0 (0), 6→8 (1), 8→6 (0).
- natural_r05, K=1, WREG recall 0.00%, risk NA, trạng thái ok, chấp nhận 2 mẫu calibration.
- Natural car WREG tại K=1 đạt recall 0.00% và risk NA trên 174 tracks. Kết quả V3 tương ứng là 31,6% recall và 14,1% risk.
