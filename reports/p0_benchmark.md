# P0 - Đo thời gian ASR/OCR

Ngày tạo: 2026-12-01 - 20 video train chọn ngẫu nhiên, seed 42 - NVIDIA GeForce RTX 4060

Powered by SMP Challenge. Sinh tự động bởi `python -m src.p0_benchmark`, không sửa tay. Chỉ chứa số liệu tổng hợp.

ASR: faster-whisper `large-v3-turbo`, float16, VAD, tự nhận ngôn ngữ. OCR: EasyOCR tiếng Anh, 8 frame/video (gồm thời gian đọc frame). Không tính thời gian nạp model.

| Bước | Thành công | Lỗi | Trung vị (s/video) | Trung bình | Lớn nhất |
|---|---|---|---|---|---|
| ASR | 20 | 0 | 1.04 | 1.74 | 9.01 |
| OCR | 20 | 0 | 1.08 | 1.35 | 4.86 |

Tải video: 20/20 thành công, 137.8 MB.

Thời lượng trung vị (metadata): mẫu 32 s, toàn bộ train 22 s.

## Ước tính cho 4,000 video train

- ASR: khoảng 1.5 giờ (0.035 s xử lý cho mỗi giây audio × 42.6 giờ video).
- OCR: khoảng 1.5 giờ (trung bình mỗi video × số video).

Độ tin cậy: **Low** - mẫu chỉ có 20 video. Chưa tính thời gian tải video.

## Tín hiệu ban đầu (chỉ trong mẫu)

- VAD phát hiện giọng nói: 16/20 video; ASR trả về chữ: 16/20. Giọng hát trong nhạc cũng có thể bị tính là giọng nói.
- OCR thấy ít nhất 1 vùng chữ: 17/20 video (chưa lọc theo độ tin cậy, có thể gồm cả watermark hoặc nhận nhầm).
