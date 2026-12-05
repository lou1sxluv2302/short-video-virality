# Bước 3.1 - Bảng đặc trưng hợp nhất

Sinh tự động bởi `python -m src.model.features`. Kiểm tra trên tập phát triển (3,400 bài). Bỏ đặc trưng nếu giá trị phổ biến nhất chiếm ≥ 99% số dòng không thiếu, hoặc độ lệch chuẩn bằng 0.

Bảng: 4,000 bài × 62 cột (`data/features/model_table.parquet`, không commit).

| Nhóm | Đặc trưng | Thiếu | Số giá trị | Giá trị phổ biến nhất | Std | Bỏ |
|---|---|---|---|---|---|---|
| control | `log_followers` | 0.0% | 2,147 | 1.0% | 1.32 |  |
| control | `post_day` | 0.0% | 3,388 | 0.1% | 140.4 |  |
| control | `log_duration` | 0.0% | 203 | 5.1% | 0.9001 |  |
| visual | `n_cuts` | 0.0% | 99 | 25.4% | 15.58 |  |
| visual | `cut_rate` | 0.0% | 2,332 | 25.4% | 0.4068 |  |
| visual | `shot_len_median` | 0.0% | 2,256 | 0.7% | 21.16 |  |
| visual | `motion_within_shot` | 0.0% | 3,399 | 0.0% | 67.3 |  |
| visual | `brightness_mean` | 0.0% | 3,399 | 0.0% | 33.56 |  |
| visual | `brightness_std` | 0.0% | 3,399 | 0.0% | 11.88 |  |
| visual | `saturation_mean` | 0.0% | 3,399 | 0.0% | 30.9 |  |
| visual | `contrast_mean` | 0.0% | 3,399 | 0.0% | 11.48 |  |
| visual | `face_frame_ratio` | 0.0% | 12 | 40.7% | 0.4233 |  |
| visual | `face_area_ratio` | 0.0% | 2,018 | 40.7% | 0.06782 |  |
| audio | `has_audio` | 0.0% | 1 | 100.0% | 0 | **bỏ** |
| audio | `is_silent` | 0.0% | 2 | 99.9% | 0.03833 | **bỏ** |
| audio | `rms_db_mean` | 0.1% | 3,392 | 0.1% | 8.861 |  |
| audio | `rms_db_std` | 0.1% | 3,392 | 0.1% | 4.466 |  |
| audio | `onset_rate` | 0.1% | 3,278 | 0.1% | 1.412 |  |
| audio | `percussive_ratio` | 0.1% | 3,389 | 0.1% | 0.2216 |  |
| audio | `tempo_strength` | 0.2% | 3,389 | 0.1% | 0.2213 |  |
| audio | `tempo_peak_ratio` | 0.6% | 3,376 | 0.1% | 0.1958 |  |
| audio | `n_tempo_candidates` | 0.0% | 5 | 75.2% | 0.637 |  |
| audio | `tempo_1` | 0.2% | 3,389 | 0.1% | 36.41 |  |
| av_sync | `has_cuts` | 0.0% | 2 | 60.6% | 0.4887 |  |
| av_sync | `beat_cut_R` | 39.4% | 2,059 | 0.0% | 0.2238 |  |
| av_sync | `beat_cut_R_excess` | 39.4% | 2,059 | 0.0% | 0.1575 |  |
| av_sync | `beat_cut_lag_ms` | 39.4% | 2,059 | 0.0% | 176.5 |  |
| av_sync | `cuts_per_beat` | 39.4% | 2,054 | 0.1% | 0.2797 |  |
| av_sync | `onset_strength_at_cut` | 39.4% | 2,059 | 0.0% | 1.015 |  |
| av_sync | `av_xcorr_max` | 0.2% | 3,393 | 0.0% | 0.08018 |  |
| av_sync | `av_xcorr_lag_ms` | 0.2% | 25 | 7.1% | 274.3 |  |
| av_sync | `av_xcorr_zero` | 0.2% | 3,393 | 0.0% | 0.07059 |  |
| text_meta | `caption_tokens` | 0.0% | 141 | 5.0% | 23.29 |  |
| text_meta | `caption_chars` | 0.0% | 466 | 1.7% | 126.4 |  |
| text_meta | `caption_unique_ratio` | 1.7% | 285 | 55.6% | 0.07628 |  |
| text_meta | `caption_generic_tags` | 0.0% | 10 | 65.2% | 1.182 |  |
| text_meta | `caption_emojis` | 0.0% | 1 | 100.0% | 0 | **bỏ** |
| text_meta | `caption_lang_en` | 0.0% | 2 | 80.0% | 0.4003 |  |
| text_meta | `caption_lang_un` | 0.0% | 2 | 88.0% | 0.325 |  |
| asr | `speech_ratio` | 0.0% | 1,839 | 25.1% | 0.4249 |  |
| asr | `asr_words` | 0.0% | 401 | 25.1% | 120.1 |  |
| asr | `words_per_min` | 25.1% | 2,234 | 0.6% | 65.09 |  |
| asr | `asr_lang_en` | 25.1% | 2 | 88.8% | 0.3148 |  |
| asr | `asr_language_prob` | 25.1% | 656 | 23.9% | 0.1679 |  |
| asr | `asr_avg_logprob` | 25.1% | 2,529 | 0.1% | 0.2912 |  |
| asr | `asr_sentiment` | 32.1% | 2,290 | 0.2% | 0.397 |  |
| ocr | `has_text` | 0.0% | 2 | 78.5% | 0.4107 |  |
| ocr | `text_frame_ratio` | 0.0% | 13 | 39.8% | 0.4177 |  |
| ocr | `text_area_ratio` | 0.0% | 2,667 | 21.5% | 0.04568 |  |
| ocr | `ocr_words` | 0.0% | 187 | 21.5% | 43.47 |  |
| ocr | `ocr_conf_mean` | 21.5% | 2,670 | 0.0% | 0.1031 |  |

## Embedding (PCA trong từng fold)

| Nhóm | Cột | Có embedding (dev) |
|---|---|---|
| text_meta | `caption_embedding` | 98.3% |
| asr | `asr_embedding` | 74.9% |
| ocr | `ocr_embedding` | 78.5% |

## Biến điều tiết (Haiku v3, cho H3)

- `form`: talk 1,017, music_edit 893, hands_on 637, capture 466, performance 387
- `intent`: promote 1,167, entertain 1,076, inform 667, personal 490

Đặc trưng bị bỏ: `has_audio`, `is_silent`, `caption_emojis`.

Loại vì nghi rò rỉ: `suggested_words` - số từ gợi ý tìm kiếm do TikTok tự sinh (`post_suggested_words`), không do người làm video viết; bài có từ gợi ý vượt kỳ vọng nhiều gấp ~3 lần (AUC đơn biến 0,65, cao nhất trong mọi đặc trưng) → nhiều khả năng là hệ quả của độ phổ biến.
