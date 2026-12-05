# Kế hoạch - Vùng tham chiếu thực hành cho hình ảnh, âm thanh, đồng bộ A-V và thời lượng

Soạn 2026-12-05. Sửa cùng ngày theo hai nguồn (rà lần hai: PS1-PS3, NS1-NS6 đã áp):
- **Quyết định của Long:** hai pipeline riêng; D1-D5 theo đề xuất.
- **Rà soát plan-reviewer:** P1-P6, N1-N13 (toàn văn ở `reports/practical_ranges_plan_review.md`).

**Trạng thái: khoá 1 ngày 2026-12-05** (sha256 ở `PLAN.md` mục 7, khối "KẾ HOẠCH VÙNG THỰC HÀNH - KHOÁ 1"). Khoá ghi sha256 của file này và của file đầu vào vào `PLAN.md` mục 7, trước mọi phép tính có dùng nhãn. Thay đổi sau khoá chỉ bằng phụ lục có ngày trong `reports/practical_ranges_plan_appendix.md`.

## 0. Bối cảnh, giả thuyết, những gì đã xem

**Vì sao làm.** Long (2026-12-05) cần đầu ra dùng được trong thực tế: đặc trưng hình ảnh, âm thanh, đồng bộ A-V và thời lượng nằm trong vùng nào thì gắn với video vượt kỳ vọng. Trọng tâm là quan hệ hình ảnh × âm thanh.

**Phục vụ giả thuyết nào (PLAN.md mục 5).** Đây là **khám phá mở rộng sau H1-H3**, gần H3 và phần A-V. Không có tiêu chí xác nhận cho SMP, và không thay kết luận H1, H2, H3.

**Đã xem trước khi ghi (N2):**
- AUC đơn biến của mọi đặc trưng SMP (`reports/p3_features.md`, ghi chú về `suggested_words`).
- Hệ số `cut_rate` và `beat_cut_R` trong mô hình H2 (`reports/p3_h2.md`, `reports/t3_h2.md`).
- Tỷ phần SHAP theo nhóm và theo dạng video (H3); ΔAUC khi thêm hoặc bỏ từng nhóm (H1, tập giữ lại).
- Bộ tự thu: H1-acc chưa phát hiện tín hiệu nội dung trong tài khoản (`reports/t3_h1.md`).
- Phân phối đặc trưng của hai bộ (plan-reviewer chỉ đếm, không xem quan hệ với nhãn).
- **Chưa xem:** tỷ lệ vượt kỳ vọng theo khoảng giá trị, theo cặp tương tác, hay trong tài khoản, với bất kỳ đặc trưng nào.

**Tên gọi đầu ra.** Không gọi là "viral".
- SMP: "**vượt kỳ vọng**", tức `popularity` cao hơn mức kỳ vọng với followers, ngày đăng và thời lượng.
- Bộ tự thu: "**vượt mức thường của kênh**".

**Giới hạn ghi trước:**
- Chỉ là tương quan.
- Tín hiệu tổng khiêm tốn (AUC 0,69 trên tập giữ lại).
- Lực kiểm trong tài khoản thấp (mục 5.5). **Kết quả dự kiến (ghi trước, Low): nhiều khả năng ít hoặc không có vùng nào đạt tiêu chí "hướng dẫn trong kênh".**

## 1. Hai pipeline

| | Pipeline A - Bản đồ giữa các kênh | Pipeline B - Hướng dẫn trong kênh |
|---|---|---|
| Dữ liệu tìm | SMP dev (3.400 bài / 2.968 user) | Bộ tự thu (2.812 video / 117 tài khoản) |
| So sánh | Bài của các user khác nhau, cùng quy mô | Video với các video khác của **chính kênh đó** |
| Câu hỏi | Kiểu video hoặc kênh nào thường vượt kỳ vọng? | Video nào vượt mức thường của kênh? Lệch khỏi mức thường của kênh theo hướng nào thì gắn với vượt mức? |
| Kiểm phụ | Tập giữ lại SMP (hậu kiểm, mô tả); bộ tự thu giữa kênh (R-smp) | - |
| Dùng cho | Chọn hướng nội dung, định vị kênh | Người làm video chỉnh từng video |

Hai bộ phân tích riêng, không trộn (CLAUDE.md mục 2).

## 2. Đặc trưng (chung cho hai pipeline)

**Chính (28):**
- **Hình ảnh:** `cut_rate`, `shot_len_median`, `motion_within_shot`, `brightness_mean`, `brightness_std`, `contrast_mean`, `saturation_mean`, `face_frame_ratio`, `face_area_ratio`.
- **Âm thanh:** `rms_db_mean`, `rms_db_std`, `onset_rate`, `percussive_ratio`, `tempo_1`, `tempo_strength`.
- **A-V** (chỉ bài có ≥ 3 cắt, `has_cuts`): `beat_cut_R`, `beat_cut_lag_ms`, `cuts_per_beat`, `onset_strength_at_cut`, `av_xcorr_max`, `av_xcorr_zero`.
- **Thời lượng:** `video_duration`.
- **Phụ (D2, báo trong mục riêng):** `speech_ratio`, `words_per_min`, `has_text`, `text_area_ratio`, `caption_chars`, `caption_generic_tags`.

**Tempo tin cậy (P5).** `tempo_1` là "tin cậy" khi `n_tempo_candidates == 1` hoặc `tempo_peak_ratio < 0,9`. `tempo_peak_ratio` là tỷ số đỉnh 2 / đỉnh 1; gần 1 nghĩa là tempo mơ hồ; quy ước pilot ≥ 0,9 là mơ hồ.
- Bài có tempo không tin cậy nằm ở một khoảng riêng trong phân tích vùng và cặp.
- Không gấp quãng tám.
- Mô hình 4.1 dùng `tempo_1` nguyên gốc kèm `tempo_peak_ratio`.

**Đặc trưng gắn với thời lượng (N4):** `video_duration`, `cut_rate`, `shot_len_median`, `words_per_min`, `speech_ratio`.
- `video_duration` chỉ phân tích với **nhãn không thời lượng**, vì nhãn chính đã trừ log(thời lượng).
- Bốn đặc trưng còn lại có độ nhạy cam kết với nhãn không thời lượng.
- Mô hình bản có thời lượng **không** dùng `video_duration` làm đặc trưng, vì đã có `log_duration` trong biến kiểm soát.

**Khoảng giá trị (P2), chia một lần trên SMP dev và áp nguyên cho mọi bộ:**
- Biến nhị phân (`has_text`): 2 mức.
- Biến có ≥ 10% bằng 0 (`cut_rate`, `face_frame_ratio`, `face_area_ratio`, `speech_ratio`, `text_area_ratio`, `caption_generic_tags`): khoảng "= 0" riêng, phần khác 0 chia 5 phân vị.
  - `face_frame_ratio` chỉ có 12 giá trị (NS6): ranh giới = giá trị rời rạc nhỏ nhất ≥ phân vị 20/40/60/80% của phần khác 0; khoảng trùng ranh giới được gộp, số khoảng thực tế ghi vào báo cáo.
  - `caption_generic_tags`: 0 / 1 / 2 / ≥ 3.
- Còn lại: 5 phân vị.
- Thiếu: khoảng riêng. A-V với bài < 3 cắt: khoảng riêng, không đưa vào phép so.
- Ranh giới khoảng lưu trong `data/results/pr_bins.json` (gitignored; là dẫn xuất SMP).

## 3. Nhãn và file đầu vào (N1, N8)

| Dùng cho | File | Cột |
|---|---|---|
| A, SMP dev | `data/results/h1_oof.parquet` | `label` theo `variant` (nhãn fit trên phần train của fold, khớp H1); đặc trưng từ `data/features/model_table.parquet` |
| A, SMP tập giữ lại | `data/results/p3_holdout_pred.parquet` | `label_dev`, `variant`. **Không đọc lại popularity**. Hậu kiểm (`p3_final_plan.md` mục 3.5.8) |
| A kiểm phụ, B | `data/labels_tiktok_self/labels.parquet` | B: `z_acc` (chính, liên tục), `label_acc` (phụ), `z_acc_nodur`, `label_acc_nodur`. A kiểm phụ: `label_smp`, `label_smp_nodur`. Đặc trưng từ `data/features_tiktok_self/model_table.parquet` |
| Dạng video | cột `form` | SMP: Haiku v3. Bộ tự thu: Haiku v6, κ trục hình thức chưa kiểm bằng gán tay (N6). Phân tích theo dạng ở bộ tự thu chỉ mô tả |

Nhãn bộ tự thu chỉ phụ thuộc lượt xem, tuổi bài và thời lượng, không phụ thuộc đặc trưng, nên dùng `labels.parquet` cho phép so không mô hình là hợp lệ.

## 4. Pipeline A - Bản đồ giữa các kênh (SMP)

### 4.1. Mô hình "hành động được" (Q4, N11)
- LightGBM: biến kiểm soát + 28 đặc trưng ở mục 2; `LGB_PARAMS`, seed 42, đúng 5 fold dev của H1. **Nhãn fit trong fold** bằng `ExpectedLabeler` qua đường `run_variant` của `h1_ablation` (`smp_dev` → `load_base(with_label=True)`, đã chặn dòng holdout). Nhãn OOF phải trùng cột `label` của `h1_oof.parquet` (kiểm, dừng nếu lệch).
- **Thước đo:** tỷ phần hành động được = (AUC_act − AUC_base) / (AUC_all − AUC_base), dùng OOF. AUC_base và AUC_all lấy từ `h1_oof.parquet`. CI bootstrap cặp theo user (2.000 lần, seed 42).
- Chạy cả bản có và không thời lượng.
- Mô hình này dùng cho ALE và SHAP ở 4.2-4.3, chỉ để mô tả.

### 4.2. Vùng đơn biến
**Ứng viên cố định cho mỗi đặc trưng** (không gộp khoảng sau khi xem):
1. "thấp": khoảng thấp nhất khác 0 (Q1) so với phần còn lại;
2. "cao": Q5 so với phần còn lại;
3. "giữa": Q2-Q4 so với Q1 + Q5, để bắt hình chữ U ngược;
4. với biến có khoảng "= 0": thêm "bằng 0" so với "khác 0";
5. biến nhị phân: 1 ứng viên. `caption_generic_tags`: "0" và "≥ 3", mỗi cái so với phần còn lại.

Mọi phép so tính trên các bài có giá trị (bỏ khoảng thiếu và bài < 3 cắt). **`tempo_1` chỉ tính trên bài có tempo tin cậy.** Với biến có khoảng "= 0": các ứng viên thấp, cao, giữa so **trong các bài khác 0**; ứng viên "bằng 0" so với mọi bài khác 0.

**Phép kiểm (P2):**
- Hồi quy logistic `y ~ in_vùng`, SE cụm theo user. p giải tích (Wald).
- **Họ BH chính (PS3):** ứng viên của **22 đặc trưng chính** (hình ảnh, âm thanh, A-V, thời lượng), tổng thể (không theo dạng). Bản có thời lượng, riêng `video_duration` dùng nhãn không thời lượng. q < 0,05. m đếm theo quy tắc trên (ước 69; plan-reviewer đếm), ghi chính xác vào báo cáo.
- **Họ BH phụ (D2):** ứng viên của 6 đặc trưng phụ, họ riêng (ước m = 17).
- Chênh lệch hiển thị = tỷ lệ dương trong vùng − ngoài vùng, CI bootstrap theo user 2.000 lần (chỉ để hiển thị).

**Một ứng viên là "vùng A" khi đủ cả bốn:**
1. q < 0,05;
2. |chênh| ≥ **5 điểm %** (D1);
3. ALE cùng chiều: trung bình ALE trong vùng trừ trung bình ALE trên toàn dải có cùng dấu với chênh lệch. ALE tự viết (N10): lưới 20 phân vị, tính trên fold test bằng mô hình của fold đó, rồi lấy trung bình 5 fold;
4. chênh lệch tính trên từng fold test cùng dấu ở ≥ 4/5 fold.

**Theo dạng video** (5 nhóm hình thức): chỉ mô tả. Báo đường tỷ lệ theo khoảng và MDE từng nhóm, không kiểm định và không gắn "vùng".

**Độ nhạy cam kết:** 4 đặc trưng gắn thời lượng với nhãn không thời lượng; báo vùng nào đổi kết luận.

### 4.3. Tương tác hình ảnh × âm thanh (8 cặp ghi trước, D3)
| # | Cặp |
|---|---|
| 1 | `cut_rate` × `tempo_1` (chỉ tempo tin cậy) |
| 2 | `cut_rate` × `onset_rate` |
| 3 | `shot_len_median` × `tempo_1` (chỉ tempo tin cậy) |
| 4 | `motion_within_shot` × `onset_rate` |
| 5 | `motion_within_shot` × `rms_db_mean` |
| 6 | `brightness_mean` × `percussive_ratio` |
| 7 | `cut_rate` × `speech_ratio` |
| 8 | `beat_cut_R` × `tempo_strength` (chỉ bài ≥ 3 cắt; không thay kết luận H2) |

Ghi chú: `cuts_per_beat` vốn là `cut_rate` / tempo, nên cặp 1 có phần trùng với đặc trưng này.

**Lực dự kiến (NS2, Low):** mỗi ô góc khoảng 1/9 mẫu (≈ 378 bài), MDE của chênh trong chênh khoảng 11-12 điểm % chưa hiệu chỉnh. Kết quả dự kiến ghi trước: nhiều khả năng không cặp nào đạt "tương tác A"; khi đó báo cáo nêu cận trên của |Δ| cho từng cặp.

**Phép kiểm (P6):**
- Chia mỗi đặc trưng thành tam phân vị dev, được bảng 3 × 3.
- **Tương phản ghi trước (chênh trong chênh)** trên 4 ô góc: Δ = [p(A cao, B cao) − p(A cao, B thấp)] − [p(A thấp, B cao) − p(A thấp, B thấp)].
- p: logistic `y ~ A_cao * B_cao` trên các bài thuộc 4 ô góc, SE cụm theo user, Wald cho hệ số tương tác.
- **Họ BH: 8 cặp, tổng thể.** "Tương tác A" khi q < 0,05 và |Δ| ≥ 5 điểm %.
- **Mô tả kèm theo:** bảng 9 ô (tỷ lệ, n, CI bootstrap theo user); ALE 2 chiều; độ lớn SHAP interaction của cặp so với hiệu ứng chính (`shap_interaction_values` trên mô hình 4.1).
- **Theo dạng** (`music_edit`, `performance`): chỉ mô tả. Ô < 30 bài ghi "không đủ". Cặp 8 ở performance (135 bài ≥ 3 cắt) chỉ mô tả.
- **Khám phá ngoài 8 cặp:** xếp hạng mọi cặp hình ảnh × âm thanh theo SHAP interaction. Không kiểm định, ghi là không ghi trước.

### 4.4. Kiểm phụ của pipeline A
Áp cho mọi vùng A và tương tác A.
- **(a) SMP tập giữ lại:** cùng phép so, dùng `label_dev`. Hậu kiểm, chỉ mô tả cùng chiều hay không.
- **(b) Bộ tự thu giữa kênh** (`label_smp`): logistic, SE cụm theo tài khoản. Tiêu chí ghi trước: cùng chiều và CI không chứa 0. Lực thấp (117 cụm), nên không đạt **không** được đọc là bác bỏ.
- **Ô tối thiểu (N7):** mỗi phía ≥ 30 video và ≥ 5 tài khoản (hoặc user). Dưới ngưỡng ghi "không kiểm được".
- **Ghi hạn chế đo lường:** phân phối lệch giữa hai bộ, ví dụ chỉ 7% video bộ tự thu rơi vào Q5 `rms_db_mean` của SMP; `face_frame_ratio` trung vị 0,25 so với 0,75; thời lượng SMP tới 600 s, bộ tự thu tới 180 s.

## 5. Pipeline B - Hướng dẫn trong kênh (bộ tự thu)

### 5.1. Phép chính (P4)
- OLS `z ~ x + FE(tài khoản)`. Chỉ dùng tài khoản có biến thiên của x; CI bootstrap theo tài khoản (2.000 lần, seed 42; tài khoản rút trùng được đặt mã mới).
- **Phép phụ:** `ConditionalLogit` (statsmodels) trên `label_acc`.
- **Ngưỡng tối thiểu:** ≥ 20 tài khoản mang thông tin; dưới ngưỡng ghi "không kiểm được".
- Đặc trưng gắn thời lượng: chạy thêm với `z_acc_nodur`. `video_duration` chỉ dùng `z_acc_nodur`.

### 5.2. B1 - Vùng A có áp được trong kênh không
- Mỗi vùng A: x = chỉ báo "trong vùng" (ranh giới của SMP).
- **Tiêu chí ghi trước:** cùng chiều với vùng A, CI bootstrap của hệ số không chứa 0.
- Báo thêm chênh lệch tỷ lệ `label_acc` trong vùng − ngoài vùng trong cùng tài khoản (trung bình có trọng số theo tài khoản).

### 5.3. B2 - Lệch khỏi mức thường của kênh
Họ riêng, ghi trước. Với mỗi đặc trưng trong 28 đặc trưng chính và phụ:
- x_c = x − trung bình x của kênh, chia độ lệch chuẩn trong kênh gộp.
- **Phép chính:** `z_acc ~ x_c + FE(tài khoản)`, kiểm hệ số của x_c. Họ BH = mọi đặc trưng, q < 0,05.
- **Ngưỡng thực hành (D1):** chênh tỷ lệ `label_acc` giữa video thuộc tam phân vị trên và dưới **trong kênh** (theo x_c) ≥ 5 điểm %.
- **Tam phân vị trong kênh (NS1):** chỉ kênh có ≥ 6 video có giá trị của x; giá trị trùng xếp theo `pid` (như `within_account_top`); chênh tỷ lệ gộp bằng trung bình có trọng số số video của từng kênh. Cùng quy tắc cho B3.
- **"Lệch B2"** khi đủ hai điều trên.
- **Mô tả:**
  - mô hình bậc hai `z_acc ~ x_c + x_c² + FE`, để thấy "vừa phải là tốt nhất";
  - bảng tam phân vị trong kênh (video thấp, vừa, cao so với kênh): `z_acc` trung bình và tỷ lệ `label_acc`.

### 5.4. B3 - Tương tác trong kênh (8 cặp ở 4.3)
- `z_acc ~ A_c * B_c + FE(tài khoản)` với đặc trưng đã trừ trung bình kênh. Kiểm hệ số tương tác; BH trên 8 cặp.
- Kèm tương phản chênh trong chênh theo tam phân vị trong kênh, quy ra tỷ lệ `label_acc`.
- "Tương tác B" khi q < 0,05 và |Δ| ≥ 5 điểm %.

### 5.5. Lực, ước trước khi khoá (P3)
- **Ước của plan-reviewer** (chỉ dùng đặc trưng, lý tưởng hoá): MDE trong tài khoản khoảng 5,5-10 điểm % (`tempo_1` 5,5; `cut_rate` 6,7; `beat_cut_R` 7,9; `rms_db_mean` 10,0), tức lớn hơn D1 trước cả khi hiệu chỉnh bội.
- **Bước 0 của statistician, trước mọi phép tính có nhãn (PS2):**
  - MDE của B1 cho **mọi ứng viên của pipeline A** (cả họ chính và phụ; chỉ báo theo ranh giới SMP áp lên bộ tự thu), và MDE của B2 cho từng đặc trưng;
  - định nghĩa: hiệu ứng cài vào nhỏ nhất (tính bằng điểm % chênh tỷ lệ `label_acc`, nhãn giả rút từ phân phối thật, giữ tỷ lệ 20%) để lực ≥ 80% ở α 0,05 chưa hiệu chỉnh, theo đúng phép kiểm của B1/B2; lưới hiệu ứng 2-20 điểm %, mỗi mức 200 lần, seed 42;
  - ghi vào phụ lục 1 kèm giờ, trước khi tính bất kỳ phép nào dùng nhãn thật.
- Đặc trưng có MDE > 2 × D1 được đánh dấu trước là "lực rất thấp".

### 5.6. Độ nhạy cam kết (N5)
1. R-acc theo `within_account_top` (top 20% trong từng kênh).
2. Bỏ tài khoản `entry_route == pilot` (cột lấy từ `acc_label.analysis_sample()`, nguồn `data/external/tiktok/accounts.csv`; file này được khoá).
3. `z_acc_nodur` cho đặc trưng gắn thời lượng.

Chỉ báo vùng hoặc lệch nào đổi kết luận.

## 6. Nhãn đầu ra cho từng vùng hoặc đặc trưng (D4)

| Nhãn | Điều kiện | Vào đâu |
|---|---|---|
| **Hướng dẫn trong kênh** | Đạt B1 (từ một vùng A), hoặc là "lệch B2" / "tương tác B" | Mục "Hướng dẫn" của báo cáo và README |
| **Đặc điểm kênh** | Vùng A, không đạt B1, và B1 đủ lực (MDE ≤ D1) | Mục "Bản đồ giữa các kênh" |
| **Chưa đủ lực trong kênh** | Vùng A, không đạt B1, và B1 lực thấp (MDE > D1) hoặc "không kiểm được" | Mục "Bản đồ giữa các kênh", ghi rõ |
| **Không dùng** | Còn lại | Chỉ trong phụ lục số liệu |

Mức tin cậy:
- "Hướng dẫn trong kênh" đạt cả B1 lẫn kiểm phụ (a) và (b): Medium.
- Chỉ đạt B2 / B3: Low-Medium, vì bộ tự thu có 117 kênh chọn tay và chưa lặp lại ở bộ khác.
- Còn lại: Low.

Nếu không có mục nào đạt "Hướng dẫn trong kênh", báo cáo nói thẳng: "chưa tìm được ngưỡng nào áp được trong một kênh; không nên tối ưu video theo các ngưỡng giữa kênh".

## 7. Kiểm soát chất lượng

**Null (P1):**
- **A:** hoán vị nhãn OOF **trong từng fold**, theo khối user (xáo cả vector nhãn giữa các user cùng số bài), 200 lần. Chạy toàn bộ phép kiểm 4.2 và 4.3 (q, |chênh|, chiều theo fold). **ALE giữ cố định** từ mô hình thật, không fit lại dưới null (PS1): null vì vậy không hiệu chuẩn tiêu chí ALE; tiêu chí ALE chỉ làm điều kiện chặt thêm.
  - FWER = tỷ lệ lần có ≥ 1 vùng A (họ chính) hoặc tương tác A.
  - Mục tiêu 5%. Quy tắc dừng (NS5): ≤ 10% thì giữ (200 lần hoán vị có sai số Monte Carlo khoảng ±3 điểm %); > 10% thì mọi vùng A chỉ còn là mô tả, không đi tiếp vào nhãn đầu ra, và ghi phụ lục.
- **B:** hoán vị `z_acc` và `label_acc` **bằng cùng một hoán vị** trong từng tài khoản (NS4), 200 lần, cho B1-B3. Cùng quy tắc.

**Đối chứng dương (N9):**
- **A:** chọn ngẫu nhiên 5 đặc trưng; với mỗi cái, đổi chỗ nhãn giữa bài âm trong Q5 và bài dương ngoài Q5 sao cho chênh lệch tăng đúng 5 điểm %, tỷ lệ chung giữ 20%. Lặp 20 lần, báo tỷ lệ phát hiện.
- **B:** đã có ở 5.5.
- Lực < 50% ở mức D1 được ghi vào hạn chế.

**Khác:**
- Seed 42.
- Phân vị và tam phân vị lấy từ SMP dev, áp nguyên. Riêng tam phân vị trong kênh của B2 và B3 tính theo từng kênh.
- Mọi số sinh tự động từ file kết quả.
- Critic rà kết quả và diễn giải trước khi viết README.
- `python -m src.devcheck` 0 ERROR.

**Hạn chế ghi sẵn:**
- `caption_chars` và `caption_generic_tags` có thể đã bị sửa sau khi đăng.
- Followers không rõ ghi lúc nào.
- `form` khác bộ phân loại giữa hai bộ dữ liệu.
- Phân phối đặc trưng lệch giữa hai bộ.
- Lực trong kênh thấp.

## 8. Code, sản phẩm, khoá (N13)

- **Code:**
  - `src/model/pr_common.py` (khoảng, ALE, phép so, bootstrap);
  - `src/model/pr_smp.py` (pipeline A, kiểm phụ a);
  - `src/model/pr_self.py` (pipeline B, kiểm phụ b của A).
  - Mỗi module có cờ `--plan-locked`, kiểm khối khoá "KẾ HOẠCH VÙNG THỰC HÀNH - KHOÁ".
- **Kết quả:** `data/results/pr_*` và `data/results_tiktok_self/pr_*` (gitignored).
- **Báo cáo:** `reports/practical_ranges.md` (sinh tự động), gồm:
  - mục "Hướng dẫn trong kênh";
  - mục "Bản đồ giữa các kênh";
  - mục "Hình ảnh × âm thanh";
  - mục phụ (D2);
  - kiểm null và đối chứng dương;
  - hạn chế.
- **README:** chỉ những mục có nhãn "Hướng dẫn trong kênh" hoặc "Đặc điểm kênh", số làm tròn, kèm câu giới hạn.
- **Khoá:** sha256 của file kế hoạch này; `model_table.parquet` (SMP và bộ tự thu); `h1_oof.parquet`; `p3_holdout_pred.parquet`; `labels.parquet`; `split.parquet`; `folds.parquet` (bộ tự thu); `data/external/tiktok/accounts.csv`; file popularity SMP train (chỉ băm byte); và code `src/labeling/expected_label.py`, `src/model/h1_ablation.py`, `src/model/features.py`, `src/labeling/acc_label.py` (PS1). Code `pr_*.py` được băm ở khoá 2 sau khi chạy thử bằng nhãn null, trước lượt thật (như P3).

**Công cụ kiểm tra (D5):** quyết sau khi thấy bảng. Lưu ý trước:
- mâu thuẫn với PLAN.md 1.2 mục 3 ("không dự đoán viral, không dùng model train trên SMP"), Long phải quyết lại khi đó;
- ranh giới tính từ SMP là dẫn xuất, không commit; chỉ công bố số làm tròn của các vùng đã lặp lại;
- công cụ ưu tiên dùng ranh giới từ bộ tự thu;
- security-auditor rà trước khi đăng.

## 9. Thứ tự thực hiện
1. Khoá 1: hash kế hoạch và file đầu vào.
2. Statistician viết `pr_*.py`.
3. Bước 0: MDE pipeline B (chỉ dùng đặc trưng) → phụ lục 1.
4. Chạy thử với nhãn hoán vị.
5. Khoá 2: hash code.
6. Chạy thật: A (4.1-4.3) → kiểm phụ A (a, b) → B (B1-B3) → null, đối chứng dương, độ nhạy.
7. Critic rà kết quả.
8. Report-writer viết báo cáo và README.

**Chi phí:** không API, không GPU. CPU ước 1-2 giờ (200 hoán vị × 2 pipeline, bootstrap, SHAP interaction).

## 10. Quyết định đã duyệt (Long, 2026-12-05)
| # | Quyết định |
|---|---|
| Cấu trúc | Hai pipeline: bản đồ giữa các kênh (SMP) và hướng dẫn trong kênh (bộ tự thu); không gọi "viral" |
| D1 | Chênh tỷ lệ tối thiểu 5 điểm % |
| D2 | Có đặc trưng phụ hành động được, mục riêng |
| D3 | Giữ 8 cặp ghi trước |
| D4 | Chỉ mục lặp lại trong kênh vào "hướng dẫn" |
| D5 | Quyết công cụ kiểm tra sau khi thấy bảng |
