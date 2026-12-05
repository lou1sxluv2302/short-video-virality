# Vùng tham chiếu thực hành: hình ảnh, âm thanh, đồng bộ A-V và thời lượng

Sinh tự động bởi `src.model.pr_smp` / `src.model.pr_self` (`--report-only`) từ `data/results/pr_*` và `data/results_tiktok_self/pr_*`. Kế hoạch `reports/practical_ranges_plan.md` (sha256 `fb554dc44b27…`, khoá 1 ngày 2026-12-05), cách đọc ở `reports/practical_ranges_plan_appendix.md`. **Khám phá**, chỉ là tương quan; không gọi là "viral". SMP: "vượt kỳ vọng" (so với followers, ngày đăng, thời lượng). Bộ tự thu: "vượt mức thường của kênh".

## Kiểm null và đối chứng dương

- **Null A** (200 hoán vị nhãn OOF trong từng fold theo khối user; ALE giữ cố định): tỷ lệ lần có ≥ 1 vùng A (họ chính) hoặc tương tác A = **4,5%** (mục tiêu 5%, dừng nếu > 10%); bỏ tiêu chí ALE: 7,0%. → giữ.
- **Null B** (200 hoán vị chung `z_acc`/`label_acc` trong từng tài khoản): tỷ lệ lần có ≥ 1 lệch B2 hoặc tương tác B = **4,5%** → giữ. B1 (mỗi vùng A một phép kiểm) không có hiệu chỉnh bội: tỷ lệ đạt dưới null lớn nhất theo vùng 5,0%; gộp cả B1: 21,5%. Không nhãn đầu ra nào phụ thuộc B1 (không vùng A nào đạt B1).
- **Hiệu chuẩn Wald B2** (tỷ lệ p < 0,05 dưới null B, danh nghĩa 5%): `words_per_min` **16%** → lệch hiệu chuẩn, đọc p/q của đặc trưng này thận trọng; các đặc trưng còn lại 2,0%-9,5%.
- **Đối chứng dương A:** cộng thêm 5 điểm % vào chênh thật của ứng viên "cao" ở 5 đặc trưng (20 lần mỗi đặc trưng). 3/5 đặc trưng được phát hiện đủ 4 tiêu chí, 4/5 nếu bỏ tiêu chí ALE. Các lần lặp gần như giống nhau, và ALE giữ cố định nên tiêu chí ALE không phản ứng với hiệu ứng cài. Phát hiện được khi chênh tổng đạt khoảng 6 điểm % và có các tín hiệu khác trong họ. Trên nền null (chạy thử), một hiệu ứng 5 điểm % đứng riêng chỉ được phát hiện khoảng 2%. Vì vậy lực ở mức D1 thấp: không đạt không có nghĩa là không có hiệu ứng.

| Đặc trưng | Chênh trước khi cài | Chênh sau khi cài (TB) | Phát hiện (4 tiêu chí) | Phát hiện (bỏ ALE) |
|---|---|---|---|---|
| `rms_db_mean` | +0,9 điểm % | +5,9 điểm % | 100% | 100% |
| `shot_len_median` | +1,1 điểm % | +6,1 điểm % | 100% | 100% |
| `tempo_1` | +1,1 điểm % | +6,1 điểm % | 100% | 100% |
| `tempo_strength` | +1,2 điểm % | +6,1 điểm % | 0% | 100% |
| `video_duration` | -1,8 điểm % | +3,2 điểm % | 0% | 0% |

## Hướng dẫn trong kênh

| Nguồn | Mục | Mức tin cậy |
|---|---|---|
| lệch B2 | `video_duration` | Low-Medium (README: Low, phụ lục 2) |

Chỉ `video_duration` đạt "lệch B2" (bộ tự thu, nhãn không kiểm soát thời lượng): video dài hơn mức thường của chính kênh có tỷ lệ vượt mức thường cao hơn khoảng 5 điểm % (tam phân vị trên so với dưới). Kết quả mong manh: q 0,046, lực thấp (MDE 13 điểm %), không giữ được khi đổi nhãn (within_account_top) hay bỏ tài khoản pilot. Có thể phản ánh cách nền tảng phân phối video dài, hoặc video dài là loại nội dung khác trong kênh. Ở SMP giữa các kênh (nhãn không thời lượng), chiều ngược lại và chưa đạt: video ngắn (Q1) +3,9 điểm % (q 0,11), video dài (Q5) -1,8 điểm % (q 0,56). Không nên đọc "dài hơn = tốt hơn" như một quy tắc. Tin cậy theo quy tắc mục 6: Low-Medium; README ghi Low (phụ lục 2). Với 27 đặc trưng hình ảnh, âm thanh, đồng bộ A-V và phụ: chưa tìm được ngưỡng nào áp được trong một kênh; không nên tối ưu video theo các ngưỡng giữa kênh.

## Bản đồ giữa các kênh (SMP dev, pipeline A)

Họ BH chính m = 69 (22 đặc trưng chính), họ phụ m = 17. Vùng A = q < 0,05, |chênh| ≥ 5 điểm %, ALE cùng chiều, cùng chiều ở ≥ 4/5 fold.

- Mô hình hành động được (có thời lượng): AUC 0,613 (baseline 0,496, all 0,652); tỷ phần hành động được 0,75 [0,63; 0,87].
- Mô hình hành động được (không thời lượng): AUC 0,601 (baseline 0,519, all 0,647); tỷ phần hành động được 0,64 [0,47; 0,79].
- "Hành động được" nghĩa là đo được và có thể chỉnh, không có nghĩa là chỉnh thì kết quả đổi.

**8 vùng A ứng với 4 tín hiệu:** tối/tương phản thấp, bão hoà cao, không có mặt người, `beat_cut_R` thô thấp. Các cột kiểm phụ ghi chênh kèm chiều; (a) tập giữ lại chỉ mô tả cùng/ngược chiều (kế hoạch 4.4); (b) đạt = cùng chiều và CI không chứa 0. Cột "cùng chiều theo form" đếm số nhóm hình thức (trong 5) có chênh cùng dấu với SMP dev, chỉ mô tả.

| Đặc trưng | Ứng viên | n trong | Tỷ lệ trong | Tỷ lệ ngoài | Chênh | CI95% (bootstrap user) | q | Cùng chiều fold | ALE (log-odds) | (a) tập giữ lại | (b) bộ tự thu giữa kênh | Cùng chiều theo form | B1 trong kênh | Nhãn đầu ra | Tin cậy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `brightness_mean` | thấp (Q1) | 680 | 25,9% | 18,5% | +7,3 điểm % | [+3,7 điểm %; +10,9 điểm %] | 0,0004 | 5/5 | +0,245 | +7,9 điểm %, cùng chiều (p 0,0697) | +0,6 điểm %, cùng chiều chưa đạt | 5/5 | không đạt, MDE 10 điểm % | Chưa đủ lực trong kênh | Low |
| `contrast_mean` | thấp (Q1) | 680 | 26,3% | 18,4% | +7,9 điểm % | [+4,1 điểm %; +11,7 điểm %] | 0,0002 | 5/5 | +0,174 | +8,2 điểm %, cùng chiều (p 0,0744) | -2,8 điểm %, ngược chiều | 5/5 | không đạt, MDE 11 điểm % | Chưa đủ lực trong kênh | Low |
| `saturation_mean` | thấp (Q1) | 680 | 15,9% | 21,0% | -5,2 điểm % | [-8,2 điểm %; -1,9 điểm %] | 0,0256 | 5/5 | -0,169 | -1,3 điểm %, cùng chiều (p 0,7759) | -3,8 điểm %, cùng chiều chưa đạt | 5/5 | không đạt, MDE 10 điểm % | Chưa đủ lực trong kênh | Low |
| `saturation_mean` | cao (Q5) | 680 | 26,3% | 18,4% | +7,9 điểm % | [+4,1 điểm %; +11,5 điểm %] | 0,0002 | 4/5 | +0,117 | -1,7 điểm %, ngược chiều | +6,0 điểm %, cùng chiều chưa đạt | 5/5 | không đạt, MDE 10 điểm % | Chưa đủ lực trong kênh | Low |
| `face_frame_ratio` | bằng 0 | 1.382 | 25,1% | 16,5% | +8,6 điểm % | [+5,8 điểm %; +11,5 điểm %] | 1,3e-07 | 5/5 | +0,102 | +11,8 điểm %, cùng chiều (p 0,0009) | -3,9 điểm %, ngược chiều | 4/5 | không đạt, MDE 13 điểm % | Chưa đủ lực trong kênh | Low |
| `face_area_ratio` | bằng 0 | 1.382 | 25,1% | 16,5% | +8,6 điểm % | [+5,8 điểm %; +11,5 điểm %] | 1,3e-07 | 5/5 | +0,198 | +11,8 điểm %, cùng chiều (p 0,0009) | -3,9 điểm %, ngược chiều | 4/5 | không đạt, MDE 13 điểm % | Chưa đủ lực trong kênh | Low |
| `beat_cut_R` | thấp (Q1) | 412 | 27,2% | 18,4% | +8,8 điểm % | [+4,1 điểm %; +13,6 điểm %] | 0,0013 | 4/5 | +0,220 | +4,7 điểm %, cùng chiều (p 0,3183) | +8,9 điểm %, đạt | 5/5 | không đạt, MDE 13 điểm % | Chưa đủ lực trong kênh | Low |
| `beat_cut_R` | giữa (Q2-Q4) | 1.235 | 17,6% | 24,0% | -6,5 điểm % | [-10,1 điểm %; -3,0 điểm %] | 0,0038 | 4/5 | -0,058 | -9,4 điểm %, cùng chiều (p 0,0201) | -6,6 điểm %, đạt | 5/5 | không đạt, MDE 12 điểm % | Chưa đủ lực trong kênh | Low |

- `saturation_mean`: không lặp lại ở tập giữ lại (thấp (Q1) -1,3 điểm %; cao (Q5) -1,7 điểm %).
- `face_frame_ratio` = 0: lặp lại ở tập giữ lại nhưng ngược chiều ở bộ tự thu (-3,9 điểm %).

Theo nhóm hình thức (chỉ mô tả): mỗi vùng cùng chiều trong 4-5/5 nhóm. Không do khác biệt giữa 5 nhóm hình thức (cùng chiều trong hầu hết nhóm), nhưng vẫn có thể là dấu vết của thể loại, tài khoản hoặc thị trường; SMP không tách được. "Không có mặt người" có thể trùng một phần với video tối do bộ dò mặt khó bắt mặt trong cảnh tối (chưa kiểm).

**Về `beat_cut_R`:** `beat_cut_R` thô phụ thuộc số lần cắt (ít cắt làm R cao giả; docstring `src/extract/av_sync_features.py` khuyên dùng `beat_cut_R_excess` khi so video khác số cắt). Vùng "R thấp" chủ yếu là video nhiều cắt, không chứng minh cắt lệch nhạc tốt hơn; không mâu thuẫn và không thay kết luận H2.

**Hậu kiểm mô tả `beat_cut_R` (không ghi trước; thêm sau phản biện, phụ lục 2; `src/explain/pr_posthoc.py`).** Trên 2.059 bài SMP dev có ≥ 3 cắt (1.834 user, tỷ lệ dương chung 20,2%; nhãn `h1_oof.parquet` bản có thời lượng; CI bootstrap user 2.000 lần, seed 42):

- Theo 5 phân vị của `beat_cut_R_excess` (R trừ mức trung bình của bộ cắt ngẫu nhiên cùng số cắt): tỷ lệ dương 18,7%-22,1%, không có xu hướng, CI các phân vị chồng nhau.
- Theo phân vị `n_cuts`: phân vị cao nhất có tỷ lệ 25,7% [21,3%; 30,3%], các phân vị còn lại 18,1%-19,6%.
- R thô: phân vị thấp nhất có tỷ lệ 27,2%, trung vị 25 cắt; phân vị cao nhất trung vị 4 cắt. Spearman R thô - `n_cuts` -0,71; `beat_cut_R_excess` - `n_cuts` +0,04.

Đọc (mô tả, Low): tín hiệu của vùng "R thô thấp" đi theo số lần cắt; khi R đã hiệu chỉnh theo số cắt, mức khớp beat không đi kèm khác biệt tỷ lệ rõ. Số cắt lại gắn với thời lượng và kiểu dựng, nên "nhiều cắt" cũng không phải ngưỡng để chỉnh.

| Biến | Phân vị | n | Tỷ lệ dương | CI95% (bootstrap user) | Trung vị số cắt |
|---|---|---|---|---|---|
| `beat_cut_R_excess` | Q1 | 412 | 20,4% | [16,6%; 24,6%] | 8 |
| `beat_cut_R_excess` | Q2 | 412 | 22,1% | [18,1%; 26,2%] | 14 |
| `beat_cut_R_excess` | Q3 | 411 | 20,0% | [15,9%; 23,9%] | 14 |
| `beat_cut_R_excess` | Q4 | 412 | 18,7% | [15,0%; 22,6%] | 12 |
| `beat_cut_R_excess` | Q5 | 412 | 19,7% | [15,8%; 23,8%] | 9 |
| `n_cuts` | Q1 | 474 | 19,6% | [16,2%; 23,4%] | 4 |
| `n_cuts` | Q2 | 361 | 18,6% | [14,5%; 22,6%] | 7 |
| `n_cuts` | Q3 | 403 | 19,1% | [15,4%; 22,9%] | 11 |
| `n_cuts` | Q4 | 432 | 18,1% | [14,6%; 21,7%] | 17 |
| `n_cuts` | Q5 | 389 | 25,7% | [21,3%; 30,3%] | 35 |
| `beat_cut_R` | Q1 | 412 | 27,2% | [22,8%; 31,7%] | 25 |
| `beat_cut_R` | Q2 | 412 | 17,7% | [14,1%; 21,7%] | 16 |
| `beat_cut_R` | Q3 | 411 | 17,3% | [13,6%; 20,9%] | 11 |
| `beat_cut_R` | Q4 | 412 | 17,7% | [14,0%; 21,3%] | 7 |
| `beat_cut_R` | Q5 | 412 | 20,9% | [17,0%; 25,2%] | 4 |

Mười ứng viên họ chính có p nhỏ nhất (mọi ứng viên trong `pr_regions.csv`):

| Đặc trưng | Ứng viên | n trong | Tỷ lệ trong | Tỷ lệ ngoài | Chênh | CI95% (bootstrap user) | q | Cùng chiều fold | ALE (log-odds) | Vùng A |
|---|---|---|---|---|---|---|---|---|---|---|
| `face_frame_ratio` | bằng 0 | 1.382 | 25,1% | 16,5% | +8,6 điểm % | [+5,8 điểm %; +11,5 điểm %] | 1,3e-07 | 5/5 | +0,102 | có |
| `face_area_ratio` | bằng 0 | 1.382 | 25,1% | 16,5% | +8,6 điểm % | [+5,8 điểm %; +11,5 điểm %] | 1,3e-07 | 5/5 | +0,198 | có |
| `saturation_mean` | cao (Q5) | 680 | 26,3% | 18,4% | +7,9 điểm % | [+4,1 điểm %; +11,5 điểm %] | 0,0002 | 4/5 | +0,117 | có |
| `contrast_mean` | thấp (Q1) | 680 | 26,3% | 18,4% | +7,9 điểm % | [+4,1 điểm %; +11,7 điểm %] | 0,0002 | 5/5 | +0,174 | có |
| `brightness_mean` | thấp (Q1) | 680 | 25,9% | 18,5% | +7,3 điểm % | [+3,7 điểm %; +10,9 điểm %] | 0,0004 | 5/5 | +0,245 | có |
| `beat_cut_R` | thấp (Q1) | 412 | 27,2% | 18,4% | +8,8 điểm % | [+4,1 điểm %; +13,6 điểm %] | 0,0013 | 4/5 | +0,220 | có |
| `beat_cut_R` | giữa (Q2-Q4) | 1.235 | 17,6% | 24,0% | -6,5 điểm % | [-10,1 điểm %; -3,0 điểm %] | 0,0038 | 4/5 | -0,058 | có |
| `saturation_mean` | thấp (Q1) | 680 | 15,9% | 21,0% | -5,2 điểm % | [-8,2 điểm %; -1,9 điểm %] | 0,0256 | 5/5 | -0,169 | có |
| `face_frame_ratio` | cao (Q5) | 793 | 13,5% | 18,5% | -5,0 điểm % | [-8,3 điểm %; -1,6 điểm %] | 0,0360 | 5/5 | -0,121 |  |
| `contrast_mean` | cao (Q5) | 680 | 16,2% | 21,0% | -4,8 điểm % | [-7,9 điểm %; -1,5 điểm %] | 0,0438 | 5/5 | -0,151 |  |

**Độ nhạy (4 đặc trưng gắn thời lượng với nhãn không thời lượng):** đổi kết luận: `speech_ratio|cao` (thành vùng A), `words_per_min|thấp` (thành vùng A).

**Theo dạng video (chỉ mô tả, không kiểm định):** MDE trung vị của các ứng viên theo nhóm hình thức: talk 8 điểm %; music_edit 10 điểm %; hands_on 12 điểm %; capture 15 điểm %; performance 13 điểm %. Đường tỷ lệ theo khoảng: `pr_bin_rates.csv`.

## Hình ảnh × âm thanh (8 cặp ghi trước)

Chênh trong chênh Δ trên 4 ô góc của bảng tam phân vị SMP dev (nhãn có thời lượng); p: Wald hệ số tương tác logistic, SE cụm theo user; BH trên 8 cặp. Tương tác A = q < 0,05 và |Δ| ≥ 5 điểm %.

| Cặp | Δ | CI95% | Cận trên |Δ| | q | Ô góc nhỏ nhất | Δ (không thời lượng) | SHAP tương tác / chính | Biên độ ALE 2 chiều | Tương tác A |
|---|---|---|---|---|---|---|---|---|---|
| `cut_rate × tempo_1` | +0,8 điểm % | [-9,7 điểm %; +11,5 điểm %] | 11,5 điểm % | 0,8973 | 237 | +1,9 điểm % | 0,058 | 0,036 |  |
| `cut_rate × onset_rate` | -1,6 điểm % | [-10,1 điểm %; +6,4 điểm %] | 10,1 điểm % | 0,8384 | 324 | -0,4 điểm % | 0,048 | 0,027 |  |
| `shot_len_median × tempo_1` | +3,0 điểm % | [-7,8 điểm %; +13,4 điểm %] | 13,4 điểm % | 0,7668 | 244 | +2,2 điểm % | 0,080 | 0,139 |  |
| `motion_within_shot × onset_rate` | +3,3 điểm % | [-4,7 điểm %; +11,3 điểm %] | 11,3 điểm % | 0,7668 | 361 | +5,3 điểm % | 0,058 | 0,055 |  |
| `motion_within_shot × rms_db_mean` | -4,8 điểm % | [-13,1 điểm %; +3,8 điểm %] | 13,1 điểm % | 0,7668 | 340 | -5,3 điểm % | 0,065 | 0,096 |  |
| `brightness_mean × percussive_ratio` | +3,6 điểm % | [-5,0 điểm %; +12,4 điểm %] | 12,4 điểm % | 0,7668 | 344 | +5,4 điểm % | 0,061 | 0,085 |  |
| `cut_rate × speech_ratio` | +3,2 điểm % | [-5,0 điểm %; +11,5 điểm %] | 11,5 điểm % | 0,7668 | 348 | +4,7 điểm % | 0,043 | 0,031 |  |
| `beat_cut_R × tempo_strength` | +9,9 điểm % | [-0,2 điểm %; +19,8 điểm %] | 19,8 điểm % | 0,3480 | 225 | +11,1 điểm % | 0,038 | 0,040 |  |

**Không cặp nào đạt.** Với từng cặp, CI 95% (chưa hiệu chỉnh bội) cho phép loại trừ chênh trong chênh ở các góc tam phân vị lớn hơn khoảng 10-20 điểm %; không loại trừ được tương tác nhỏ hơn, tương tác ở vùng giữa, hay tương tác chỉ có ở một dạng video. Trong kênh chưa ước được lực nên không nêu cận.

Gợi ý khám phá yếu: `beat_cut_R × tempo_strength` Δ +9,9 điểm % [-0,2 điểm %; +19,8 điểm %], không lặp lại trong kênh, dùng R thô.

Khám phá ngoài 8 cặp (không ghi trước, không kiểm định): cặp hình ảnh × âm thanh có SHAP tương tác lớn nhất: `saturation_mean × percussive_ratio` 0,0212; `face_area_ratio × percussive_ratio` 0,0203; `face_frame_ratio × onset_rate` 0,0158; `face_area_ratio × onset_rate` 0,0156; `face_area_ratio × rms_db_std` 0,0149; `saturation_mean × tempo_1` 0,0147; `brightness_mean × rms_db_mean` 0,0124; `brightness_mean × percussive_ratio` 0,0122 (ghi trước).

**Trong kênh (B3):**

| Cặp | TK mang thông tin | Hệ số tương tác (z) | q | Δ tỷ lệ (tam phân vị trong kênh) | Tương tác B |
|---|---|---|---|---|---|
| `cut_rate × tempo_1` | 113 | +0,022 | 0,9390 | +7,9 điểm % |  |
| `cut_rate × onset_rate` | 115 | +0,016 | 0,9390 | -1,9 điểm % |  |
| `shot_len_median × tempo_1` | 116 | -0,002 | 0,9390 | -3,4 điểm % |  |
| `motion_within_shot × onset_rate` | 116 | +0,008 | 0,9390 | +0,0 điểm % |  |
| `motion_within_shot × rms_db_mean` | 116 | -0,006 | 0,9390 | -4,9 điểm % |  |
| `brightness_mean × percussive_ratio` | 116 | +0,017 | 0,9390 | +3,0 điểm % |  |
| `cut_rate × speech_ratio` | 115 | +0,042 | 0,8152 | +13,4 điểm % |  |
| `beat_cut_R × tempo_strength` | 105 | +0,002 | 0,9390 | +2,1 điểm % |  |

## Lệch khỏi mức thường của kênh (B2, bộ tự thu)

`z_acc ~ x_c + FE(tài khoản)`, x_c = x trừ trung bình kênh chia SD trong kênh gộp; p Wald cụm theo tài khoản; BH trên 28 đặc trưng. Chênh = tỷ lệ `label_acc` tam phân vị trên - dưới trong kênh (kênh ≥ 6 video). Lệch B2 = q < 0,05, |chênh| ≥ 5 điểm %, cùng dấu.

| Đặc trưng | Nhóm | TK | Hệ số (z / 1 SD) | CI95% (bootstrap TK) | q | Chênh tam phân vị | Bậc hai x_c² | MDE (bước 0) | Lệch B2 |
|---|---|---|---|---|---|---|---|---|---|
| `cut_rate` | hình ảnh | 115 | +0,025 | [-0,015; +0,071] | 0,8761 | +2,2 điểm % | +0,005 | 14 điểm % |  |
| `shot_len_median` | hình ảnh | 116 | -0,013 | [-0,058; +0,021] | 0,9640 | -3,4 điểm % | +0,005 | 15 điểm % |  |
| `motion_within_shot` | hình ảnh | 116 | +0,028 | [-0,009; +0,064] | 0,6668 | +0,7 điểm % | -0,010 | 12 điểm % |  |
| `brightness_mean` | hình ảnh | 116 | +0,020 | [-0,025; +0,064] | 0,9640 | +2,4 điểm % | -0,027 | 12 điểm % |  |
| `brightness_std` | hình ảnh | 116 | -0,017 | [-0,064; +0,040] | 0,9640 | +0,4 điểm % | +0,001 | 12 điểm % |  |
| `contrast_mean` | hình ảnh | 116 | +0,007 | [-0,035; +0,047] | 0,9640 | -2,4 điểm % | -0,032 | 11 điểm % |  |
| `saturation_mean` | hình ảnh | 116 | -0,001 | [-0,048; +0,050] | 0,9640 | +0,6 điểm % | -0,017 | 11 điểm % |  |
| `face_frame_ratio` | hình ảnh | 112 | +0,003 | [-0,035; +0,041] | 0,9640 | -2,7 điểm % | -0,028 | 13 điểm % |  |
| `face_area_ratio` | hình ảnh | 113 | -0,008 | [-0,048; +0,030] | 0,9640 | -5,2 điểm % | -0,009 | 15 điểm % |  |
| `rms_db_mean` | âm thanh | 116 | +0,008 | [-0,033; +0,047] | 0,9640 | +0,2 điểm % | -0,036 | 12 điểm % |  |
| `rms_db_std` | âm thanh | 116 | +0,007 | [-0,028; +0,041] | 0,9640 | +3,4 điểm % | -0,021 | 14 điểm % |  |
| `onset_rate` | âm thanh | 116 | +0,011 | [-0,028; +0,049] | 0,9640 | +1,0 điểm % | -0,039 | 11 điểm % |  |
| `percussive_ratio` | âm thanh | 116 | +0,054 | [+0,014; +0,092] | 0,1051 | +3,3 điểm % | -0,037 | 11 điểm % |  |
| `tempo_1` | âm thanh | 116 | +0,003 | [-0,043; +0,055] | 0,9640 | -1,5 điểm % | -0,013 | 16 điểm % |  |
| `tempo_strength` | âm thanh | 116 | -0,028 | [-0,076; +0,014] | 0,8467 | -2,7 điểm % | -0,015 | 11 điểm % |  |
| `beat_cut_R` | đồng bộ A-V | 105 | -0,040 | [-0,089; +0,007] | 0,6668 | -3,5 điểm % | +0,017 | 16 điểm % |  |
| `beat_cut_lag_ms` | đồng bộ A-V | 105 | -0,017 | [-0,060; +0,026] | 0,9640 | -3,2 điểm % | -0,026 | 15 điểm % |  |
| `cuts_per_beat` | đồng bộ A-V | 105 | +0,031 | [-0,024; +0,086] | 0,8761 | -0,4 điểm % | -0,002 | 18 điểm % |  |
| `onset_strength_at_cut` | đồng bộ A-V | 105 | +0,005 | [-0,044; +0,059] | 0,9640 | +0,2 điểm % | -0,002 | 17 điểm % |  |
| `av_xcorr_max` | đồng bộ A-V | 105 | -0,020 | [-0,069; +0,027] | 0,9640 | -2,5 điểm % | +0,001 | 18 điểm % |  |
| `av_xcorr_zero` | đồng bộ A-V | 105 | -0,003 | [-0,051; +0,050] | 0,9640 | -0,6 điểm % | +0,005 | 17 điểm % |  |
| `video_duration` | thời lượng | 116 | +0,075 | [+0,028; +0,121] | 0,0464 | +5,1 điểm % | -0,006 | 13 điểm % | có |
| `speech_ratio` | phụ | 116 | +0,029 | [-0,009; +0,067] | 0,6668 | +3,9 điểm % | -0,077 | 12 điểm % |  |
| `words_per_min` | phụ | 114 | -0,003 | [-0,038; +0,088] | 0,9640 | +3,2 điểm % | -0,004 | > 20 điểm % |  |
| `has_text` | phụ | 87 | +0,013 | [-0,038; +0,057] | 0,9640 | +1,5 điểm % | +0,010 | 16 điểm % |  |
| `text_area_ratio` | phụ | 115 | -0,006 | [-0,042; +0,033] | 0,9640 | +0,9 điểm % | -0,001 | 14 điểm % |  |
| `caption_chars` | phụ | 116 | +0,042 | [+0,012; +0,083] | 0,1388 | +8,1 điểm % | -0,011 | 16 điểm % |  |
| `caption_generic_tags` | phụ | 71 | +0,002 | [-0,043; +0,059] | 0,9640 | -1,1 điểm % | +0,003 | 20 điểm % |  |

**Độ nhạy B (5.6):** within_account_top: `video_duration` (dev_B2: không đạt); no_pilot: `video_duration` (dev_B2: không đạt).
Bỏ tài khoản pilot còn 2.519 video / 105 tài khoản.

## Mục phụ (D2): lời nói, chữ trên màn hình, caption

Họ BH riêng m = 17; cùng bốn tiêu chí. `caption_*` có thể đã bị sửa sau khi đăng.

| Đặc trưng | Ứng viên | n trong | Tỷ lệ trong | Tỷ lệ ngoài | Chênh | CI95% (bootstrap user) | q | Cùng chiều fold | ALE (log-odds) | Vùng (họ phụ) |
|---|---|---|---|---|---|---|---|---|---|---|
| `text_area_ratio` | bằng 0 | 730 | 25,6% | 18,5% | +7,2 điểm % | [+3,5 điểm %; +10,8 điểm %] | 0,0003 | 5/5 | +0,175 | có |
| `has_text` | có | 2.670 | 18,5% | 25,6% | -7,2 điểm % | [-10,8 điểm %; -3,5 điểm %] | 0,0003 | 5/5 | -0,002 | có |
| `caption_chars` | thấp (Q1) | 682 | 25,1% | 18,7% | +6,3 điểm % | [+2,9 điểm %; +9,9 điểm %] | 0,0019 | 5/5 | +0,277 | có |
| `speech_ratio` | bằng 0 | 853 | 24,0% | 18,6% | +5,4 điểm % | [+2,2 điểm %; +8,7 điểm %] | 0,0034 | 5/5 | +0,060 | có |
| `caption_generic_tags` | bằng 0 | 2.218 | 18,3% | 23,2% | -4,9 điểm % | [-8,1 điểm %; -1,6 điểm %] | 0,0045 | 5/5 | -0,051 |  |
| `caption_chars` | cao (Q5) | 678 | 15,5% | 21,1% | -5,6 điểm % | [-8,8 điểm %; -2,4 điểm %] | 0,0047 | 5/5 | -0,149 | có |
| `speech_ratio` | cao (Q5) | 1.019 | 15,9% | 20,5% | -4,6 điểm % | [-7,9 điểm %; -1,4 điểm %] | 0,0109 | 4/5 | -0,078 |  |
| `text_area_ratio` | cao (Q5) | 534 | 14,2% | 19,5% | -5,3 điểm % | [-8,6 điểm %; -1,7 điểm %] | 0,0109 | 5/5 | -0,192 | có |

## Hạn chế

- Chỉ là tương quan; tín hiệu tổng khiêm tốn (AUC tập giữ lại 0,69); SMP ~1 bài/user nên không tách được video khỏi tài khoản.
- Khoảng 130 phép kiểm chia trong 5 họ BH riêng (A chính, A phụ, tương tác A, B2, B3); không hiệu chỉnh chung giữa các họ, B1 và kiểm phụ không hiệu chỉnh bội.
- Nhiều kênh của bộ tự thu được tìm qua hashtag kiểu transition/montage nên quần thể kênh khác SMP (ví dụ phân bố có mặt người khác).
- Bộ dò cắt còn sai số đếm (`reports/p1_cut_validation.md`) và thước đo khớp beat chỉ phân biệt yếu so với nhãn tai người (`reports/p3_beat_validation.md`); sai số đo làm pha loãng các chênh A-V.
- Ranh giới khoảng tính từ SMP là dẫn xuất của dữ liệu SMP: không công bố ngưỡng số; báo cáo này và README chỉ ghi tên phân vị (Q1, Q2-Q4, Q5, bằng 0). Ranh giới nằm trong `data/results/pr_bins.json` (không commit).
- Lực trong kênh thấp (bước 0, phụ lục 1); không đạt B1 không có nghĩa là không có hiệu ứng trong kênh.
- Followers không rõ ghi lúc nào; `caption_chars`, `caption_generic_tags` có thể đã sửa sau khi đăng.
- `form`: SMP dùng Haiku v3, bộ tự thu Haiku v6 (κ trục hình thức v6 chưa kiểm bằng gán tay).
- Phân phối đặc trưng lệch giữa hai bộ (ví dụ `rms_db_mean`, `face_frame_ratio`, thời lượng tới 600 s so với 180 s); ranh giới SMP áp lên bộ tự thu có thể rơi vào vùng thưa.
- Tiêu chí ALE không được hiệu chuẩn bởi null (ALE giữ cố định), chỉ làm điều kiện chặt thêm.

## Chạy

- Pipeline A: 1,0 phút (null 0,1); pipeline B: 0,6 phút. Nhãn OOF lệch so với `h1_oof.parquet`: {'with_duration': 0, 'no_duration': 0}.
