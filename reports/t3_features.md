# Bước 3.1 - Bảng đặc trưng hợp nhất (bộ TikTok tự thu)

Sinh tự động bởi `SVV_DATASET=tiktok_self python -m src.model.features`. Kiểm tra trên tập phát triển (2,812 bài). Bỏ đặc trưng nếu giá trị phổ biến nhất chiếm ≥ 99% số dòng không thiếu, hoặc độ lệch chuẩn bằng 0.

Bảng: 2,812 bài × 68 cột (`data/features_tiktok_self/model_table.parquet`, không commit).

| Nhóm | Đặc trưng | Thiếu | Số giá trị | Giá trị phổ biến nhất | Std | Bỏ |
|---|---|---|---|---|---|---|
| control | `log_followers` | 0.0% | 112 | 2.9% | 0.9653 |  |
| control | `post_day` | 0.0% | 2,812 | 0.0% | 159.7 |  |
| control | `log_duration` | 0.0% | 149 | 6.8% | 0.81 |  |
| control | `log_age` | 0.0% | 2,812 | 0.0% | 0.7945 |  |
| visual | `n_cuts` | 0.0% | 93 | 28.9% | 16.62 |  |
| visual | `cut_rate` | 0.0% | 1,907 | 28.9% | 0.4073 |  |
| visual | `shot_len_median` | 0.0% | 1,825 | 2.2% | 12.82 |  |
| visual | `motion_within_shot` | 0.0% | 2,811 | 0.1% | 59.99 |  |
| visual | `brightness_mean` | 0.0% | 2,811 | 0.1% | 32.77 |  |
| visual | `brightness_std` | 0.0% | 2,811 | 0.1% | 13.22 |  |
| visual | `saturation_mean` | 0.0% | 2,811 | 0.1% | 30.76 |  |
| visual | `contrast_mean` | 0.0% | 2,811 | 0.1% | 10.11 |  |
| visual | `face_frame_ratio` | 0.0% | 9 | 31.8% | 0.4015 |  |
| visual | `face_area_ratio` | 0.0% | 2,226 | 20.8% | 0.06002 |  |
| audio | `has_audio` | 0.0% | 1 | 100.0% | 0 | **bỏ** |
| audio | `is_silent` | 0.0% | 1 | 100.0% | 0 | **bỏ** |
| audio | `rms_db_mean` | 0.0% | 2,811 | 0.1% | 10.07 |  |
| audio | `rms_db_std` | 0.0% | 2,811 | 0.1% | 3.971 |  |
| audio | `onset_rate` | 0.0% | 2,714 | 0.2% | 1.434 |  |
| audio | `percussive_ratio` | 0.0% | 2,810 | 0.1% | 0.2372 |  |
| audio | `tempo_strength` | 0.1% | 2,808 | 0.1% | 0.2245 |  |
| audio | `tempo_peak_ratio` | 0.3% | 2,802 | 0.1% | 0.1726 |  |
| audio | `n_tempo_candidates` | 0.0% | 5 | 71.5% | 0.6396 |  |
| audio | `tempo_1` | 0.1% | 2,808 | 0.1% | 36.21 |  |
| av_sync | `has_cuts` | 0.0% | 2 | 60.9% | 0.4881 |  |
| av_sync | `beat_cut_R` | 39.2% | 1,710 | 0.1% | 0.2305 |  |
| av_sync | `beat_cut_R_excess` | 39.2% | 1,711 | 0.1% | 0.1729 |  |
| av_sync | `beat_cut_lag_ms` | 39.2% | 1,710 | 0.1% | 160.1 |  |
| av_sync | `cuts_per_beat` | 39.2% | 1,710 | 0.1% | 0.2668 |  |
| av_sync | `onset_strength_at_cut` | 39.1% | 1,712 | 0.1% | 0.799 |  |
| av_sync | `av_xcorr_max` | 0.0% | 2,810 | 0.1% | 0.07569 |  |
| av_sync | `av_xcorr_lag_ms` | 0.0% | 25 | 9.5% | 265.2 |  |
| av_sync | `av_xcorr_zero` | 0.0% | 2,810 | 0.1% | 0.07389 |  |
| text_meta | `caption_tokens` | 0.0% | 166 | 6.2% | 34.5 |  |
| text_meta | `caption_chars` | 0.0% | 441 | 3.3% | 153.3 |  |
| text_meta | `caption_unique_ratio` | 3.3% | 322 | 58.1% | 0.08443 |  |
| text_meta | `caption_generic_tags` | 0.0% | 6 | 76.2% | 0.6994 |  |
| text_meta | `caption_emojis` | 0.0% | 15 | 50.8% | 1.877 |  |
| text_meta | `caption_lang_en` | 0.0% | 2 | 57.7% | 0.4942 |  |
| text_meta | `caption_lang_un` | 0.0% | 2 | 71.2% | 0.4528 |  |
| asr | `speech_ratio` | 0.0% | 1,482 | 28.7% | 0.4177 |  |
| asr | `asr_words` | 0.0% | 393 | 28.7% | 121.4 |  |
| asr | `words_per_min` | 28.7% | 1,737 | 0.8% | 122.8 |  |
| asr | `asr_lang_en` | 28.7% | 2 | 61.8% | 0.4859 |  |
| asr | `asr_language_prob` | 28.7% | 761 | 8.8% | 0.2131 |  |
| asr | `asr_avg_logprob` | 28.7% | 1,991 | 0.1% | 0.3436 |  |
| asr | `asr_sentiment` | 38.0% | 1,687 | 1.4% | 0.3642 |  |
| ocr | `has_text` | 0.0% | 2 | 73.8% | 0.44 |  |
| ocr | `text_frame_ratio` | 0.0% | 10 | 32.7% | 0.4201 |  |
| ocr | `text_area_ratio` | 0.0% | 2,074 | 26.2% | 0.03101 |  |
| ocr | `ocr_words` | 0.0% | 204 | 26.2% | 61.62 |  |
| ocr | `ocr_conf_mean` | 26.2% | 2,074 | 0.0% | 0.1088 |  |

## Embedding (PCA trong từng fold)

| Nhóm | Cột | Có embedding (dev) |
|---|---|---|
| text_meta | `caption_embedding` | 96.7% |
| asr | `asr_embedding` | 71.3% |
| ocr | `ocr_embedding` | 73.8% |

## Biến điều tiết (Haiku v6, cho H3)

- `form`: talk 724, music_edit 697, performance 697, capture 372, hands_on 322
- `intent`: entertain 1,214, promote 730, personal 535, inform 333

Đặc trưng bị bỏ: `has_audio`, `is_silent`.

Loại vì nghi rò rỉ: `suggested_words` - số từ gợi ý tìm kiếm do TikTok tự sinh (`post_suggested_words`), không do người làm video viết; bài có từ gợi ý vượt kỳ vọng nhiều gấp ~3 lần (AUC đơn biến 0,65, cao nhất trong mọi đặc trưng) → nhiều khả năng là hệ quả của độ phổ biến. Số liệu này đo trên SMP; bộ TikTok tự thu không thu từ gợi ý.
