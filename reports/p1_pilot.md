# P1 - Báo cáo pilot

Ngày tạo: 2026-12-01 - 300 video train chọn ngẫu nhiên, seed 42.

Powered by SMP Challenge. Sinh tự động bởi `python -m src.p1_report`, không sửa tay. Chỉ chứa số liệu tổng hợp, **không dùng nhãn `popularity`**.

## 1. Kết quả chạy và thời gian

Giây/video tính trong một tiến trình. Các bước visual, audio, av_sync chạy song song nhiều tiến trình nên thời gian thực tế ngắn hơn tổng số giây.

| Bước | Thành công | Thiếu/lỗi | Trung vị (s) | Trung bình (s) | Lớn nhất (s) |
|---|---|---|---|---|---|
| download | 300 | 0 | 2.87 | 3.09 | 9.92 |
| text_meta | 300 | 0 | 0.00 | 0.00 | 0.00 |
| visual | 300 | 0 | 2.60 | 3.64 | 36.02 |
| audio | 300 | 0 | 0.59 | 1.06 | 9.99 |
| av_sync | 300 | 0 | 0.03 | 0.15 | 4.17 |
| asr | 300 | 0 | 0.66 | 1.08 | 11.58 |
| ocr | 300 | 0 | 0.92 | 1.00 | 3.83 |

## 2. Độ phủ

| Chỉ số | Kết quả |
|---|---|
| Có audio | 300/300 (100.0%) |
| Có audio nhưng im lặng | 1/300 (0.3%) |
| Có lời nói theo VAD (gồm cả giọng hát) | 229/300 (76.3%) |
| VAD >= 20% thời lượng và ASR >= 5 từ | 171/300 (57.0%) |
| Có chữ trên màn hình (OCR, độ tin cậy >= 0,4) | 247/300 (82.3%) |
| Có chữ ở ít nhất một nửa số frame | 187/300 (62.3%) |
| Có mặt người ở ít nhất 1 frame | 189/300 (63.0%) |
| >= 3 lần cắt | 197/300 (65.7%) |
| Không có lần cắt nào | 82/300 (27.3%) |

## 3. Tempo

Kiểm tra lỗi của luận văn cũ (86% giá trị dồn vào 122,5-123 BPM). `tempo_peak_ratio` gần 1 nghĩa là tempo mơ hồ.

| Chỉ số | Kết quả |
|---|---|
| Có ứng viên tempo | 299/300 |
| `tempo_1`: Q1 / trung vị / Q3 (BPM) | 78.6 / 105.3 / 141.6 |
| Nằm trong 122,5-123 BPM | 0.0% |
| Giá trị hay gặp nhất (làm tròn 1 BPM) | 72 BPM, 2.7% |
| Tempo mơ hồ (`tempo_peak_ratio` >= 0,9) | 97/299 (32.4%) |

## 4. Đồng bộ cắt-beat

Chỉ gồm video có >= 3 lần cắt và tìm được tempo. `R` thô bị thổi phồng khi có ít lần cắt, nên cần đọc cùng `beat_cut_p` và `beat_cut_R_excess` (đã so với các lần cắt ngẫu nhiên).

| Số lần cắt | Video | R: Q1 / trung vị / Q3 | R_excess trung vị | p < 0,05 |
|---|---|---|---|---|
| Tất cả | 197 | 0.32 / 0.45 / 0.65 | 0.053 | 41/197 (20.8%) |
| 3-5 | 41 | 0.59 / 0.73 / 0.87 | 0.063 | 3/41 (7.3%) |
| 6-10 | 57 | 0.43 / 0.58 / 0.71 | 0.084 | 15/57 (26.3%) |
| 11-20 | 56 | 0.32 / 0.41 / 0.53 | 0.066 | 15/56 (26.8%) |
| >= 21 | 43 | 0.17 / 0.26 / 0.32 | 0.016 | 8/43 (18.6%) |

Nếu mọi video đều cắt ngẫu nhiên, khoảng 5% vẫn có p < 0,05. Chưa hiệu chỉnh kiểm định nhiều lần, nên không dùng ngưỡng này để kết luận cho từng video.

Trong 41 video có p < 0,05: độ lệch Q1 / trung vị / Q3 là -127 / -59 / 38 ms (âm = cắt sớm hơn beat; chỉ xác định trong ±nửa beat).

## 5. Chất lượng đặc trưng

### Gần hằng số (một giá trị chiếm >= 99%)

| Bước | Đặc trưng | Tỷ lệ giá trị phổ biến nhất |
|---|---|---|
| text_meta | `caption_emojis` | 100.0% |
| audio | `has_audio` | 100.0% |
| audio | `is_silent` | 99.7% |
| asr | `asr_has_audio` | 100.0% |

### Thiếu >= 20%

| Bước | Đặc trưng | Tỷ lệ thiếu |
|---|---|---|
| audio | `tempo_4` | 21.0% |
| av_sync | `beat_cut_R` | 34.3% |
| av_sync | `beat_cut_R_excess` | 34.3% |
| av_sync | `beat_cut_p` | 34.3% |
| av_sync | `beat_cut_lag_ms` | 34.3% |
| av_sync | `beat_cut_bpm` | 34.3% |
| av_sync | `cuts_per_beat` | 34.3% |
| av_sync | `onset_strength_at_cut` | 34.3% |
| asr | `words_per_min` | 23.7% |
| asr | `asr_language` | 23.7% |
| asr | `asr_language_prob` | 23.7% |
| asr | `asr_avg_logprob` | 23.7% |

### Embedding và sentiment

| Đặc trưng | Có giá trị |
|---|---|
| `caption_embedding` | 296/300 (98.7%) |
| `asr_embedding` | 229/300 (76.3%) |
| `ocr_embedding` | 247/300 (82.3%) |
| `asr_sentiment` | 205/300 (68.3%) |

### Kiểm tra chéo

Thời lượng giải mã lệch quá 2 giây so với metadata: 0/300 (0.0%). Độ lệch trung vị: 0.38 s.
