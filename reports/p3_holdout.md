# P3 - Mở tập giữ lại (một lần): H1 xác nhận, H2 phụ

Sinh tự động bởi `$env:PYTHONUTF8=1; .venv\Scripts\python.exe -m src.model.p3_holdout --plan-locked` từ `p3_holdout_h1.csv`, `p3_holdout_h2.csv`, `p3_holdout_h2_coef.csv`, `p3_holdout_meta.json`. Kế hoạch: `reports/p3_final_plan.md` (sha256 `ac015a2b50a2…`), mục 3. Diễn giải theo hướng tương quan, không nhân quả.

## 1. Dữ liệu và fit cuối (mục 3.1-3.2)

- Tập phát triển: 3.400 bài / 2.968 user, dùng **toàn bộ** để fit nhãn, PCA(16) và LightGBM (tham số cố định, seed 42).
- Tập giữ lại: 539 bài / 520 user (không trùng user với dev). Chỉ dùng để đánh giá.
- Ngưỡng nhãn = phân vị 80% của z trên dev: có thời lượng 1,123; không thời lượng 1,139.
- Đặc trưng theo nhóm (sau khi bỏ gần hằng như dev: `has_audio`, `is_silent`, `caption_emojis`): hình ảnh 10; âm thanh 8; đồng bộ A-V 9; caption/tag 6 + 16 PC; lời nói (ASR) 7 + 16 PC; chữ trên màn hình (OCR) 5 + 16 PC.
- Kiểm tra trước khi đọc nhãn: hàm fit cuối chạy trên fold 0 của dev trùng `h1_oof.parquet` (chênh lớn nhất 0, nhãn lệch 0 bài); R tính lại từ bảng đặc trưng trùng `music_score` (0 bài lệch).
- Dự đoán tập giữ lại (sinh trước khi đọc nhãn) so với `p3_holdout_pred_frozen.parquet`: trùng (dung sai 0).
- Ngoại suy của nhãn dev trên tập giữ lại (tính trước khi đọc nhãn): ngày đăng sau ngày dev cuối 0,0-41,2 ngày (trung bình 21,4); phần ngày đăng quy ra z = β_ngày × (ngày - ngày dev cuối) / độ phân tán: có thời lượng trung bình +0,020, lớn nhất |.| 0,052; không thời lượng trung bình +0,020, lớn nhất |.| 0,050; log(followers) ngoài khoảng dev: 0 bài (0,0%).
- So sánh dev với tập giữ lại **chỉ để tham khảo**: dev là AUC gộp OOF của 5 mô hình với 5 ngưỡng; tập giữ lại là 1 mô hình, 1 ngưỡng.

## 2. H1 trên tập giữ lại (xác nhận, mục 3.3)

**Kết luận chính: có thời lượng, ngưỡng dev.** ΔAUC(all - baseline) = **+0,1552** (CI95% [+0,0730; +0,2368]; AUC all 0,6880) → **lặp lại trên tập giữ lại** (CI95% không chứa 0 và ΔAUC ≥ 0,01). Ước lượng dev +0,156 nằm trong CI95% của tập giữ lại.

**Không thời lượng, ngưỡng dev.** ΔAUC(all - baseline) = **+0,1378** (CI95% [+0,0513; +0,2249]; AUC all 0,6733) → **lặp lại trên tập giữ lại** (CI95% không chứa 0 và ΔAUC ≥ 0,01). Ước lượng dev +0,128 nằm trong CI95% của tập giữ lại.

Quy tắc ghi trước: nếu hai bản thời lượng cho cách đọc khác nhau, kết luận chính vẫn theo bản có thời lượng; chênh lệch được nêu là kết quả phụ thuộc vào việc kiểm soát thời lượng, không chọn bản thuận lợi hơn. Ở đây hai bản cho cùng cách đọc.

### AUC so với 0,5 (mô tả, B1)

Quy tắc ghi trước: nếu CI95% của AUC(baseline) - 0,5 nằm hẳn dưới 0 thì ΔAUC có một phần đến từ việc baseline kém hơn ngẫu nhiên; nếu khi đó H1 "lặp lại" thì mức tin cậy hạ còn Low-Medium.

| Bản | Ngưỡng | Mô hình | AUC - 0,5 | CI95% bootstrap user |
|---|---|---|---|---|
| có thời lượng | ngưỡng dev (chính) | baseline | +0,0327 | [-0,0323; +0,0992] |
| có thời lượng | ngưỡng dev (chính) | all | +0,1880 | [+0,1314; +0,2454] |
| có thời lượng | top 20% trong tập giữ lại (độ nhạy) | baseline | +0,0130 | [-0,0510; +0,0795] |
| có thời lượng | top 20% trong tập giữ lại (độ nhạy) | all | +0,1863 | [+0,1298; +0,2422] |
| không thời lượng | ngưỡng dev (chính) | baseline | +0,0355 | [-0,0264; +0,0950] |
| không thời lượng | ngưỡng dev (chính) | all | +0,1733 | [+0,1161; +0,2332] |
| không thời lượng | top 20% trong tập giữ lại (độ nhạy) | baseline | +0,0231 | [-0,0362; +0,0829] |
| không thời lượng | top 20% trong tập giữ lại (độ nhạy) | all | +0,1735 | [+0,1178; +0,2315] |

### Nhãn dương và độ nhạy ngưỡng (cam kết N2)

Ngưỡng dev áp lên tập giữ lại có thể cho tỷ lệ dương xa 20% (user không có bài nào trong mẫu SMP trước mốc, ngày đăng ngoại suy ~6 tuần, bài cuối kỳ có thể chưa tích luỹ đủ). Độ nhạy: ngưỡng = top 20% của z tính trong tập giữ lại.

| Bản | Ngưỡng | Nhãn dương | AUC baseline | AUC all | ΔAUC | CI95% | SE bootstrap | MDE ≈ 2,8 × SE (mô tả, không phải lực hậu kiểm) | Đọc theo tiêu chí (chỉ dòng có thời lượng + ngưỡng dev là kết luận) |
|---|---|---|---|---|---|---|---|---|---|
| có thời lượng | ngưỡng dev (chính) | 104/539 (19,3%) | 0,5327 | 0,6880 | +0,1552 | [+0,0730; +0,2368] | 0,0414 | 0,116 | lặp lại trên tập giữ lại |
| có thời lượng | top 20% trong tập giữ lại (độ nhạy) | 108/539 (20,0%) | 0,5130 | 0,6863 | +0,1734 | [+0,0925; +0,2531] | 0,0407 | 0,114 | lặp lại trên tập giữ lại |
| không thời lượng | ngưỡng dev (chính) | 104/539 (19,3%) | 0,5355 | 0,6733 | +0,1378 | [+0,0513; +0,2249] | 0,0433 | 0,121 | lặp lại trên tập giữ lại |
| không thời lượng | top 20% trong tập giữ lại (độ nhạy) | 108/539 (20,0%) | 0,5231 | 0,6735 | +0,1504 | [+0,0663; +0,2354] | 0,0426 | 0,119 | lặp lại trên tập giữ lại |

CI: bootstrap cặp theo user, 2.000 lần, seed 42 (số lượt dùng được: 2.000). MDE tham chiếu ước trước khi mở (Low): ≈ 0,11-0,12; cột MDE ở trên chỉ mô tả độ chính xác đạt được, không dùng để đọc lại kết luận.

### Bảng cấu hình phụ - có thời lượng, ngưỡng dev (chỉ báo ΔAUC và CI, không gắn nhãn "đạt")

| Cấu hình | AUC giữ lại | ΔAUC vs baseline | CI95% | AUC dev (OOF) | ΔAUC dev |
|---|---|---|---|---|---|
| baseline (chỉ biến kiểm soát) | 0,5327 |  |  | 0,4960 |  |
| + hình ảnh | 0,5961 | +0,0634 | [-0,0172; +0,1460] | 0,5951 | +0,0991 |
| + âm thanh | 0,5904 | +0,0577 | [-0,0243; +0,1421] | 0,5226 | +0,0266 |
| + đồng bộ A-V | 0,5866 | +0,0539 | [-0,0247; +0,1311] | 0,5393 | +0,0433 |
| + caption/tag | 0,5946 | +0,0619 | [-0,0171; +0,1395] | 0,6313 | +0,1353 |
| + lời nói (ASR) | 0,6348 | +0,1021 | [+0,0142; +0,1836] | 0,5827 | +0,0867 |
| + chữ trên màn hình (OCR) | 0,6079 | +0,0752 | [-0,0117; +0,1601] | 0,6054 | +0,1094 |
| all (mọi nhóm) | 0,6880 | +0,1552 | [+0,0730; +0,2368] | 0,6517 | +0,1557 |
| chỉ nội dung (không biến kiểm soát) | 0,6688 | +0,1361 | [+0,0544; +0,2202] | 0,6404 | +0,1444 |

Bỏ từng nhóm khỏi `all` (ΔAUC = AUC(all) - AUC(all bỏ nhóm)):

| Nhóm bị bỏ | AUC | ΔAUC (all - bỏ nhóm) | CI95% | ΔAUC dev |
|---|---|---|---|---|
| hình ảnh | 0,6481 | +0,0399 | [-0,0001; +0,0781] | +0,0206 |
| âm thanh | 0,6981 | -0,0102 | [-0,0318; +0,0116] | -0,0046 |
| đồng bộ A-V | 0,6779 | +0,0101 | [-0,0147; +0,0345] | +0,0006 |
| caption/tag | 0,6906 | -0,0026 | [-0,0361; +0,0313] | +0,0229 |
| lời nói (ASR) | 0,6715 | +0,0164 | [-0,0143; +0,0465] | +0,0014 |
| chữ trên màn hình (OCR) | 0,6658 | +0,0221 | [-0,0061; +0,0526] | +0,0066 |

### Bảng cấu hình phụ - không thời lượng, ngưỡng dev (chỉ báo ΔAUC và CI, không gắn nhãn "đạt")

| Cấu hình | AUC giữ lại | ΔAUC vs baseline | CI95% | AUC dev (OOF) | ΔAUC dev |
|---|---|---|---|---|---|
| baseline (chỉ biến kiểm soát) | 0,5355 |  |  | 0,5190 |  |
| + hình ảnh | 0,5803 | +0,0448 | [-0,0391; +0,1248] | 0,5996 | +0,0807 |
| + âm thanh | 0,5686 | +0,0331 | [-0,0523; +0,1143] | 0,5187 | -0,0003 |
| + đồng bộ A-V | 0,5906 | +0,0551 | [-0,0301; +0,1367] | 0,5519 | +0,0329 |
| + caption/tag | 0,5650 | +0,0295 | [-0,0484; +0,1106] | 0,6155 | +0,0965 |
| + lời nói (ASR) | 0,6030 | +0,0675 | [-0,0139; +0,1451] | 0,5771 | +0,0581 |
| + chữ trên màn hình (OCR) | 0,6158 | +0,0802 | [-0,0028; +0,1623] | 0,6029 | +0,0839 |
| all (mọi nhóm) | 0,6733 | +0,1378 | [+0,0513; +0,2249] | 0,6472 | +0,1282 |
| chỉ nội dung (không biến kiểm soát) | 0,6634 | +0,1279 | [+0,0405; +0,2152] | 0,6419 | +0,1229 |

Bỏ từng nhóm khỏi `all` (ΔAUC = AUC(all) - AUC(all bỏ nhóm)):

| Nhóm bị bỏ | AUC | ΔAUC (all - bỏ nhóm) | CI95% | ΔAUC dev |
|---|---|---|---|---|
| hình ảnh | 0,6467 | +0,0266 | [-0,0076; +0,0608] | +0,0132 |
| âm thanh | 0,6614 | +0,0120 | [-0,0114; +0,0353] | -0,0044 |
| đồng bộ A-V | 0,6540 | +0,0193 | [-0,0061; +0,0475] | -0,0025 |
| caption/tag | 0,6779 | -0,0046 | [-0,0414; +0,0312] | +0,0253 |
| lời nói (ASR) | 0,6757 | -0,0024 | [-0,0362; +0,0304] | -0,0007 |
| chữ trên màn hình (OCR) | 0,6487 | +0,0246 | [-0,0090; +0,0570] | +0,0026 |

## 3. H2 trên tập giữ lại (phụ, lực thấp, mục 3.4)

- Bài có ≥ 3 cắt: 341. M = (H + R) / 2 (Haiku v6). M thiếu (lỗi Haiku sau 2 lần chạy lại hoặc không có dòng v6): 0 bài, bị bỏ. Thiếu theo biến: `beat_cut_R` 0, `M` 0, `z` 0, `cut_rate` 0, `log_duration` 0.
- Đủ dữ liệu cho mô hình: 341 bài / 330 user. M trung bình 0,51; M = 1: 86; M = 0: 118.
- OLS **fit lại trên tập giữ lại** (không dùng hệ số dev), sai số chuẩn cụm theo user; CI chính: bootstrap theo user (2.000 lần, seed 42). Tập giữ lại gần 1 bài/user nên gần bằng bootstrap theo bài.

**Độ dốc `beat_cut_R` tại M = 1 (có thời lượng): +0,018** z / 1 đơn vị R, CI95% bootstrap [-1,211; +1,226]. Quy đổi: 1 SD của R ↔ +0,004 SD của z (CI [-0,254; +0,257]). Chỉ đọc hướng và CI, không kết luận xác nhận hay bác bỏ.

| Phân tích | n | Độ dốc tại M = 1 | CI95% bootstrap user | CI95% SE cụm | Độ dốc tại M = 0 |
|---|---|---|---|---|---|
| Chính: `z ~ beat_cut_R*M + log_duration*M + cut_rate*M` | 341 | +0,018 | [-1,211; +1,226] | [-1,254; +1,291] | -0,324 |
| Không thời lượng: `z_nodur ~ beat_cut_R*M + cut_rate*M` | 341 | -0,061 | [-1,163; +1,010] | [-1,180; +1,057] | -0,025 |
| Độ nhạy M = R (chỉ quy tắc đặc trưng) | 341 | +0,035 | [-0,952; +1,027] | [-0,977; +1,048] | -0,534 |

Hệ số mô hình chính (mô tả; không đọc p từng hệ số):

| Hệ số | Ước lượng | SE cụm | CI95% (SE cụm) |
|---|---|---|---|
| `Intercept` | +0,7196 | 0,9797 | [-1,2005; +2,6397] |
| `beat_cut_R` | -0,3240 | 0,5617 | [-1,4250; +0,7770] |
| `M` | -1,0375 | 1,3312 | [-3,6467; +1,5716] |
| `beat_cut_R:M` | +0,3424 | 0,9455 | [-1,5108; +2,1956] |
| `log_duration` | -0,0996 | 0,1625 | [-0,4182; +0,2189] |
| `log_duration:M` | +0,2325 | 0,2227 | [-0,2041; +0,6690] |
| `cut_rate` | -0,5359 | 0,5035 | [-1,5227; +0,4509] |
| `cut_rate:M` | +0,5790 | 0,6234 | [-0,6428; +1,8008] |

## 4. Mức tin cậy

- H1 trên tập giữ lại: **Medium** (quy tắc ghi trước khi xem kết quả: lặp lại → Medium vì một tập giữ lại 539 bài, `popularity` chưa rõ đo gì, chỉ là tương quan; lặp lại nhưng CI của AUC baseline nằm hẳn dưới 0,5 → Low-Medium; còn lại → Low).
- H2 trên tập giữ lại: **Low** (lực thấp, thước đo khớp beat phân biệt yếu, AUC ~0,7 với nhãn tay).

## 5. Hạn chế

- Ngày đăng của tập giữ lại nằm sau khoảng dev: hệ số ngày đăng của nhãn phải ngoại suy (~6 tuần).
- User tập giữ lại không có bài nào trong mẫu SMP trước mốc (tài khoản có thể đã lâu năm); bài cuối kỳ có thể chưa tích luỹ đủ `popularity`.
- `popularity` chưa rõ đo gì; followers không rõ ghi lúc nào và có thể đã tăng nhờ chính video.
- Sau lần mở này, mọi dùng thêm `popularity` tập giữ lại (H3, caption, so sánh bộ tự thu...) là **hậu kiểm**, không có tiêu chí (mục 3.5.8).
- Thời gian chạy: 7,2 phút.
