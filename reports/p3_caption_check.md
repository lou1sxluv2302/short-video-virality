# Kiểm tra nhóm caption/tag

Sinh tự động bởi `python -m src.explain.caption_check`. Cùng thiết lập CV như H1 (bản có thời lượng, không có `suggested_words`). ΔAUC: bootstrap cặp theo user, 2,000 lần.

Thành phần caption: số đo đơn giản (`caption_tokens`, `caption_chars`, `caption_unique_ratio`, `caption_generic_tags`, `caption_lang_en`, `caption_lang_un`) và 16 PC của embedding caption. Biến thêm vào: hình thức + ý định Haiku v3 (one-hot), quốc gia `post_location` (8 nước nhiều nhất, one-hot).

## 1. AUC từng cấu hình

| Cấu hình | AUC (OOF) |
|---|---|
| baseline | 0.4960 |
| +cap_scalar | 0.5487 |
| +cap_emb | 0.6309 |
| +caption | 0.6313 |
| +axes | 0.5791 |
| +axes+caption | 0.6423 |
| +loc | 0.5374 |
| +loc+caption | 0.6349 |
| +axes+loc | 0.5925 |
| +axes+loc+caption | 0.6492 |
| +rest | 0.6289 |
| +rest+caption | 0.6530 |
| +rest+axes+loc | 0.6386 |
| +rest+axes+loc+caption | 0.6503 |

## 2. Số đo đơn giản hay embedding?

| Cấu hình | ΔAUC vs baseline | CI95% |
|---|---|---|
| +cap_scalar | +0.0527 | [+0.0242; +0.0791] |
| +cap_emb | +0.1349 | [+0.1032; +0.1664] |
| +caption | +0.1353 | [+0.1028; +0.1675] |

## 3. Caption còn thêm bao nhiêu khi đã biết các yếu tố khác?

| So sánh | AUC không caption | AUC có caption | ΔAUC | CI95% |
|---|---|---|---|---|
| caption so với chỉ biến kiểm soát | 0.4960 | 0.6313 | +0.1353 | [+0.1028; +0.1675] |
| caption khi đã biết hình thức + ý định (Haiku v3) | 0.5791 | 0.6423 | +0.0632 | [+0.0366; +0.0901] |
| caption khi đã biết quốc gia | 0.5374 | 0.6349 | +0.0975 | [+0.0657; +0.1292] |
| caption khi đã biết hình thức, ý định, quốc gia | 0.5925 | 0.6492 | +0.0567 | [+0.0301; +0.0827] |
| caption khi đã có mọi nhóm nội dung khác | 0.6289 | 0.6530 | +0.0241 | [+0.0087; +0.0400] |
| caption khi đã có tất cả ở trên | 0.6386 | 0.6503 | +0.0116 | [-0.0033; +0.0265] |

## 4. Từ/tag

Bảng chi tiết (từ xuất hiện ≥ 40 bài) ở `data/results/caption_tokens.csv` (không commit vì chứa văn bản dataset). 134 từ; tỷ lệ dương dao động 5.6%-34.8% (trung bình chung 20.0%); tương quan giữa lift của từ và dự đoán trung bình của mô hình +caption: 0.51.

Thời gian chạy: 1.4 phút.
