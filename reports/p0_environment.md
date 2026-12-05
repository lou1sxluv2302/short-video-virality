# P0 - Kiểm tra môi trường GPU

Ngày tạo: 2026-12-01 - Python 3.11.9 - Windows-10-10.0.26300-SP0

Sinh tự động bởi `python -m src.check_env`, không sửa tay.

| Thành phần | Kết quả | Giây | Chi tiết |
|---|---|---|---|
| PyTorch | OK | 0.2 | NVIDIA GeForce RTX 4060, 8.0 GiB, CUDA build 12.6 |
| faster-whisper | OK | 30.3 | large-v3-turbo, float16: encoder và decoder chạy được trên CUDA |
| EasyOCR | OK | 9.9 | đọc ảnh thử ra 'HELLO 2026' |

Số giây gồm cả thời gian tải/nạp model, dùng dữ liệu tổng hợp. **Không** phải thời gian xử lý mỗi video.

Phiên bản: torch 2.14.1+cu126, ctranslate2 4.9.1, faster-whisper 1.2.1, easyocr 1.7.2, librosa 0.11.0, lightgbm 4.7.0, shap 0.51.0.
