> Lưu nguyên văn từ báo cáo của `plan-reviewer` (2026-12-05) về bản nháp đầu của `reports/practical_ranges_plan.md`. Agent không có quyền ghi file nên coordinator chép lại; nội dung không sửa.

# Rà kế hoạch `reports/practical_ranges_plan.md` (nháp 2026-12-05)

**Kết luận: chưa khoá được.** Có 6 điểm PHẢI SỬA trước khi khoá. Nặng nhất là ba điểm: (1) kiểm null "hoán vị trong user" gần như vô nghĩa trên SMP; (2) định nghĩa "vùng" và họ BH chưa chạy được thành thuật toán; (3) lực của bước (c) trong tài khoản thấp hơn D1, trong khi D4 lại bắt buộc phải qua (c).

Phạm vi kiểm: tôi chỉ đếm cột, tỷ lệ thiếu, cấu trúc nhãn theo tài khoản và phương sai đặc trưng trong tài khoản. Không xem quan hệ giữa đặc trưng và nhãn. Không đọc popularity holdout. Không ghi file kế hoạch; file review không ghi (toàn văn nằm ở đây).

---

## PHẢI SỬA (trước khi khoá)

### P1. Kiểm null "hoán vị trong user" gần như vô nghĩa trên SMP (mục 6, dòng 124). Tin cậy: High
- **Bằng chứng:** dev có 3.400 bài / 2.968 user, chỉ 267 user có hơn 1 bài. Như vậy 2.701 user (91%), tức khoảng 79% số bài, chỉ có 1 bài. Hoán vị trong user để nguyên nhãn của gần 80% số bài, nên "null" gần trùng dữ liệu thật: tỷ lệ vùng đạt nhầm sẽ phồng lên hoặc mất ý nghĩa.
- **Cách sửa:**
  - SMP: hoán vị nhãn OOF **trong từng fold** (ngưỡng 20% vốn riêng theo fold), theo khối user: xáo cả vector nhãn giữa các user có cùng số bài. Có thể thêm phân tầng theo `form` khi kiểm theo dạng.
  - Bộ tự thu: hoán vị trong tài khoản thì hợp lý, nên dùng cho null của 4.3(c).
  - Ghi rõ "≤ 5%" nghĩa là tỷ lệ lần hoán vị có **ít nhất 1** vùng đạt (FWER dưới null toàn cục).
  - Ghi quy tắc dừng: nếu vượt 5% thì làm gì (không báo vùng nào, hay siết tiêu chí rồi ghi phụ lục).

### P2. Định nghĩa "vùng" và họ kiểm định 4.2 chưa thành thuật toán (dòng 63-76). Tin cậy: High
- **Cỡ họ kiểm định:**
  - 28 đặc trưng (9 hình ảnh + 6 âm thanh + 6 A-V + 1 thời lượng + 6 phụ), mỗi đặc trưng 5 khoảng. Cộng các khoảng "thiếu" và "< 3 cắt", được khoảng 146 khoảng mỗi tầng.
  - Nhân 6 tầng (tổng + 5 dạng) được **khoảng 880 phép kiểm**.
  - Nếu "vùng" là mọi đoạn liền kề thì mỗi đặc trưng có 15 đoạn, tổng 28 × 15 × 6 ≈ **2.520 ứng viên**.
  - Kế hoạch không nói BH chạy trên khoảng hay trên vùng, và không nói các khoảng được gộp thành vùng theo quy tắc nào. Đây đúng là chỗ "garden of forking paths".
- **BH với p từ bootstrap 2.000 lần không chạy được.** p nhỏ nhất là khoảng 1/2.000 = 5e-4, trong khi ngưỡng BH cho phép kiểm đầu tiên là 0,05/880 ≈ 5,7e-5. Ngoài ra "CI không chứa tỷ lệ chung **sau BH**" lẫn CI với p; nếu muốn CI hiệu chỉnh thì phải dùng CI kiểu FCR (Benjamini-Yekutieli).
- **Phép so không thống nhất:** dòng 11 so "trong vùng với ngoài vùng", dòng 71 so "khoảng với tỷ lệ chung" (khoảng nằm trong tỷ lệ chung).
- **Chưa định nghĩa:** "ALE cùng chiều" (ALE là một đường cong) và "cùng chiều 4/5 fold" (đại lượng nào, tính trên fold test với nhãn OOF hay không).
- **Không chia được 5 khoảng theo phân vị cho đặc trưng có nhiều giá trị trùng** (SMP dev):

| Đặc trưng | Giá trị trùng |
|---|---|
| `face_frame_ratio` | 40,7% bằng 0, chỉ 12 giá trị |
| `face_area_ratio` | 40,7% bằng 0 |
| `has_text` | nhị phân, 78,5% bằng 1 |
| `caption_generic_tags` | 65% bằng 0 |
| `cut_rate` | 25,4% bằng 0 |
| `speech_ratio` | 25% bằng 0 |
| `text_area_ratio` | 21,5% bằng 0 |

- **Cách sửa:**
  - Ghi trước một tập ứng viên cố định, ví dụ mỗi khoảng đơn lẻ, "2 khoảng thấp nhất" và "2 khoảng cao nhất". Vùng = dãy liền kề lớn nhất mà mọi khoảng đều đạt và cùng dấu. Không gộp sau khi xem.
  - p tính giải tích: hồi quy logistic in/out với SE cụm theo user, hoặc so hai tỷ lệ có hiệu chỉnh cụm. Bootstrap chỉ dùng cho CI hiển thị.
  - BH trên đúng tập ứng viên đó. Ghi rõ số m.
  - Giá trị 0 là một khoảng riêng; phân vị chỉ tính trên phần khác 0. Biến nhị phân giữ 2 mức.
  - "ALE cùng chiều" = trung bình ALE trong vùng trừ trung bình ALE toàn dải, cùng dấu với chênh tỷ lệ.

### P3. Lực của (c) thấp hơn D1, nên D4 gần như chắc chắn cho ra "không có hướng dẫn" (4.3, 4.5, D1, D4). Tin cậy: Medium
- **Ước MDE** (α 0,05, lực 80%, tỷ lệ nền khoảng 20%, chưa hiệu chỉnh bội):
  - SMP dev tổng, vùng 20% (680 bài so với 2.720 bài): khoảng **4,8 điểm %**. Với BH m ≈ 880, ở thứ hạng đầu cần khoảng **8,4 điểm**.
  - Nhóm performance (387 bài, khoảng 77 so với 310): khoảng **14 điểm** chưa hiệu chỉnh, khoảng 25 điểm nếu hiệu chỉnh chặt.
  - Bộ tự thu (b), giữa tài khoản: hiệu ứng thiết kế theo cụm (117 tài khoản, trung bình 24 video; R-smp có 21 tài khoản không có nhãn dương nào) có thể đẩy MDE lên khoảng 10 điểm. Đây là ước đoán, Low.
  - Bộ tự thu (c), trong tài khoản: tôi ước từ phương sai trong tài khoản của chỉ báo "nằm trong 20% trên của SMP dev" (chỉ dùng đặc trưng, lý tưởng hoá). Kết quả khoảng **5,5-10 điểm**: `tempo_1` 5,5; `cut_rate` 6,7; `beat_cut_R` 7,9 (n = 1.711); `rms_db_mean` 10,0. Tất cả đều > D1 = 5 trước khi hiệu chỉnh bội.
- **Hệ quả:** không đạt (c) hiện được dán nhãn "chỉ giữa tài khoản", tức là lẫn "không đủ lực" với "không có hiệu ứng trong tài khoản".
- **Cách sửa:**
  - Thêm nhãn "chưa đủ lực để kiểm trong tài khoản".
  - Tính MDE của (c) cho từng đặc trưng **trước khi khoá**. Có thể làm từ phương sai đặc trưng trong tài khoản cộng tỷ lệ nền, không cần nhìn quan hệ với nhãn.
  - Dùng z_acc liên tục làm phép chính cho (c) (xem P4) để tăng lực.
  - Ghi trước kết quả dự kiến: "nhiều khả năng không vùng nào đạt (c)".

### P4. Đặc tả 4.3(c): logistic hiệu ứng cố định theo tài khoản (dòng 85). Tin cậy: High
- **Bằng chứng** (`data/labels_tiktok_self/labels.parquet`):
  - R-acc là top 20% **toàn bộ** của z_acc, ngưỡng chung (`acc_label.py`: AccLabeler, `TOP = 0.20`), **không** phải top 20% trong từng tài khoản. Bản trong tài khoản là `within_account_top`, chỉ dùng cho độ nhạy.
  - Tách hoàn toàn ở hiệu ứng chính là nhỏ: 4 tài khoản không có nhãn dương nào, 1 tài khoản toàn nhãn dương. Còn 112 tài khoản mang thông tin, với 2.741 video.
  - Vấn đề thật xuất hiện khi chạy theo dạng video (music_edit/performance trong tài khoản) và ở bảng 3 × 3 của 4.4: ô rỗng, tách hoàn toàn, sai lệch do quá nhiều tham số hiệu ứng cố định.
  - Bootstrap theo tài khoản cùng với hiệu ứng cố định đòi phải đặt mã mới cho tài khoản bị rút trùng.
- **Cách sửa:**
  - Phép chính: OLS `z_acc ~ in_vùng + FE(tài khoản)`. Riêng thời lượng dùng `z_acc_nodur`. CI bootstrap theo tài khoản.
  - Phép phụ: conditional logit trên `label_acc` (`statsmodels.discrete.conditional_models.ConditionalLogit`, có sẵn trong statsmodels 0.15).
  - Báo số tài khoản có cả video trong lẫn ngoài vùng. Đặt ngưỡng tối thiểu, ví dụ ≥ 20 tài khoản mang thông tin; dưới ngưỡng thì ghi "không kiểm được".
  - Ghi rõ dùng nhãn nào: `labels.parquet` hay `oof_acc`.

### P5. Ngưỡng tin cậy của `tempo_1` chưa ghi, và chiều của nó dễ hiểu ngược (dòng 46; ảnh hưởng cặp 1 và 3 ở 4.4). Tin cậy: High
- **Bằng chứng:**
  - `src/extract/audio.py:103`: `tempo_peak_ratio` = đỉnh 2 / đỉnh 1. Gần 1 là tempo **mơ hồ**, nên "đủ tin cậy" là tỷ số **thấp**.
  - Khi chỉ có 1 ứng viên, tỷ số là NaN (0,6% SMP), mà đó lại là trường hợp tempo rõ nhất.
  - Pilot dùng quy ước ≥ 0,9 = mơ hồ (`reports/p1_pilot.md:45`). Trung vị SMP là 0,83.
- **Cách sửa:** ghi một con số cụ thể (ví dụ tin cậy khi tỷ số < 0,9 hoặc `n_tempo_candidates == 1`), và ghi rõ:
  - bài không tin cậy nằm ở một khoảng riêng;
  - có áp quy tắc này cho mô hình 4.1 không;
  - có gấp quãng tám không (lỗi gấp đôi/nửa tempo đã gặp ở A3b).

### P6. Đặc tả 4.4 (tương tác) chưa đủ để chạy và để kiểm lặp lại (dòng 104-108). Tin cậy: High
- **Phép kiểm và họ BH chưa nói:** phép kiểm tương tác 4 bậc tự do là Wald với hiệp phương sai cụm theo user hay LR? Họ BH là 8 cặp, hay 8 × (tổng + music_edit + performance) = 24?
- **Ô quá nhỏ:** dev performance có ≥ 3 cắt chỉ **135** bài (capture 67). Cặp 8 (`beat_cut_R` × `tempo_strength`) ở performance còn khoảng 15 bài/ô. Nên bỏ hoặc ghi trước là "chỉ mô tả".
- **Chưa có tiêu chí lặp lại cho một tương tác** ("qua 4.3 (a)-(c)"). Cách sửa: ghi trước một tương phản duy nhất, ví dụ chênh trong chênh (cao/cao − cao/thấp) − (thấp/cao − thấp/thấp), cùng dấu và CI không chứa 0.
- **Ghi chú thêm:** `cuts_per_beat` vốn là `cut_rate`/tempo nên cặp 1 đã gần như có sẵn trong đặc trưng. Cặp 8 trùng với H2 (đã có kết quả không phát hiện); phải ghi là không thay kết luận H2.

---

## NÊN SỬA

### N1. Nguồn nhãn holdout cho 4.3(a) chưa ghi (dòng 81). Tin cậy: High
- `load_holdout_popularity` từ chối mọi nơi gọi khác `src.model.p3_holdout` (`src/labeling/expected_label.py:81-90`).
- Nhãn holdout đã có sẵn trong `data/results/p3_holdout_pred.parquet` (cột `z`, `label_dev`, `label_holdout`, `variant`).
- Cách sửa: ghi rõ 4.3(a) chỉ đọc file này, dùng `label_dev` (ngưỡng dev, như phép chính của p3), không đọc lại popularity. Đúng với `p3_final_plan.md:126` (mục 3.5.8, hậu kiểm).

### N2. Thiếu mục "Đã xem gì trước khi ghi" (như `p3_final_plan.md` mục 0). Tin cậy: High
Những gì đã từng xem:
- AUC đơn biến của mọi đặc trưng SMP đã được tính (`reports/p3_features.md:76`: "cao nhất trong mọi đặc trưng").
- Hệ số `cut_rate` và `beat_cut_R` đã hiện ra trong `reports/p3_h2.md` và `reports/t3_h2.md` (ví dụ `cut_rate` +0,383).
- Tỷ phần SHAP theo nhóm (H3) và drop-one của H1 đã xem.

Câu "chưa nhìn dữ liệu" ở dòng 94 nên nói chính xác những gì đã thấy.

### N3. Chưa ghi việc này phục vụ giả thuyết nào (PLAN.md mục 5, "Mỗi việc mới: ghi nó phục vụ H nào"). Tin cậy: High
Cần ghi đây là khám phá mở rộng sau H1-H3 (gần H3 và phần A-V của mục 7.C), theo yêu cầu của Long ngày 2026-12-05, không có tiêu chí xác nhận cho SMP.

### N4. Độ nhạy thời lượng chưa đủ (CLAUDE.md mục 2 và 6: "luôn báo cáo có/không có duration"). Tin cậy: High
- Kế hoạch chỉ dùng `z_nodur` cho riêng `video_duration`. Các đặc trưng gắn với thời lượng (`cut_rate`, `shot_len_median`, `words_per_min`, `speech_ratio`) cũng nên có bản không thời lượng.
- 4.1 đang dùng cả control `log_duration` lẫn đặc trưng `video_duration` (trùng nhau). Cần ghi rõ bỏ `video_duration` khỏi mô hình bản có thời lượng.

### N5. Độ nhạy đã cam kết cho bộ tự thu chưa có (WORKFLOW.md E, dòng 51). Tin cậy: Medium
Ví dụ: chỉ s1, bỏ pilot, tập hài hoà (như `t3_compare`), `within_account_top` cho R-acc. Chọn và ghi trước, hoặc ghi rõ là không làm.

### N6. `form` không cùng nguồn giữa hai bộ (dòng 76). Tin cậy: High
- SMP dùng Haiku v3; bộ tự thu dùng **Haiku v6** (`reports/t3_features.md:70`; `src/model/features.py:27`).
- κ của trục hình thức theo v6 chưa kiểm bằng gán tay (N-10 của kế hoạch bộ tự thu). PLAN.md:279 ghi v4 từng làm κ giảm từ 0,60 xuống 0,48.
- Cách sửa: kiểm lặp lại theo dạng trên bộ tự thu chỉ là mô tả, và phải ghi rõ khác bộ phân loại.

### N7. Phân phối lệch khi áp ranh giới khoảng của SMP cho bộ tự thu (dòng 123). Tin cậy: Medium
- Chỉ **7%** video bộ tự thu rơi vào 20% trên của `rms_db_mean` theo SMP. Có thể do chuẩn hoá âm lượng khi tải lại; cần ghi là hạn chế đo lường.
- `face_frame_ratio` trung vị 0,25 (SMP) so với 0,75 (bộ tự thu).
- Thời lượng SMP dài tới 600 s, bộ tự thu cắt ở 180 s.
- Cách sửa: thêm quy tắc ô tối thiểu, ví dụ mỗi phía ≥ 30 video và ≥ 5 tài khoản, dưới ngưỡng thì ghi "không kiểm được".

### N8. Nguồn nhãn cho dev chưa ghi. Tin cậy: Medium
- Nên dùng nhãn OOF trong `data/results/h1_oof.parquet` (cột `label`, `variant`), khớp với H1.
- Phân vị chia khoảng tính trên toàn dev là chấp nhận được vì chỉ dùng đặc trưng, nhưng cần ghi rõ.
- Bộ tự thu: dùng `labels.parquet` hay `oof_acc`.

### N9. Đối chứng dương và quy tắc dừng (mục 6, dòng 125). Tin cậy: Medium
- Chưa nói cài vùng giả bằng cách nào: đặc trưng nào, đổi nhãn ra sao để tỷ lệ chung vẫn 20%, chạy bao nhiêu lần.
- Chưa nói lực dưới mức nào thì làm gì.

### N10. ALE chưa có thư viện. Tin cậy: High
Trong `.venv` không có `alibi` hay `PyALE`. Cần ghi là tự viết, lưới bao nhiêu khoảng, tính trên fold test của từng mô hình OOF hay trên toàn dev.

### N11. Q4 chưa có thước đo cụ thể (mục 4.1). Tin cậy: Medium
Ví dụ: tỷ phần = (AUC hành động được − baseline) / (AUC all − baseline), CI bootstrap cặp theo user trên OOF, dùng lại `h1_oof.parquet`.

### N12. Công cụ kiểm tra và license (mục 5, dòng 119). Tin cậy: Low-Medium
- **Mâu thuẫn với PLAN.md 1.2 mục 3:** demo được ghi là "Không dự đoán viral, không dùng model train trên SMP". Một bảng ngưỡng rút từ nhãn SMP, nói video "trong/ngoài vùng vượt kỳ vọng", trên thực tế là một bộ dự đoán dạng quy tắc. Cần Long quyết sửa PLAN 1.2 trước.
- **License:** CLAUDE.md mục 7 coi đặc trưng, nhãn và model là Derivative Works. Một file ranh giới phân vị tính trên đặc trưng SMP nên được đối xử cùng mức (gitignored).
- **Cách an toàn:**
  - Chỉ công bố các vùng **đã lặp lại**, dưới dạng con số làm tròn trong báo cáo (như các số tổng hợp đã có trong `p3_results.md`), kèm NOTICE và "Powered by SMP Challenge".
  - Công cụ ưu tiên dùng ranh giới tính từ bộ tự thu.
  - Security-auditor rà trước khi đăng.
- Trong repo không có văn bản license SMP để tôi đối chiếu, nên mức tin cậy Low.

### N13. Khoá. Tin cậy: Medium
Nên khoá cả tên module, đường dẫn file kết quả và sha256 của file đầu vào (`model_table.parquet`, `h1_oof.parquet`, `p3_holdout_pred.parquet`, `labels.parquet`), như cách đã khoá P3.

---

## ỔN (đã kiểm)

- **Đặc trưng mục 3:**
  - Đủ 28/28 cột, cùng tên ở `data/features/model_table.parquet` (4.000 × 62) và `data/features_tiktok_self/model_table.parquet` (2.812 × 68).
  - Tỷ lệ thiếu tương đương: A-V khoảng 39% ở cả hai bộ; `words_per_min` 24,4% / 28,7%; còn lại ≤ 0,6%.
  - `video_duration` có trong bộ tự thu (float 2-180; SMP là int 2-600).
  - `form` có ở cả hai bộ (khác nguồn, xem N6).
- **Số liệu trong kế hoạch khớp dữ liệu:** dev 3.400, holdout 539, 2.812 / 117, performance 387, AUC holdout 0,688.
- Đánh dấu tập giữ lại là hậu kiểm, không có tiêu chí: đúng với `p3_final_plan.md:126`.
- **SHAP interaction khả thi:** 3.400 × khoảng 31 × 31 × 8 byte ≈ 26 MB. LightGBM 300 cây, 15 lá; shap 0.51 và lightgbm 4.7 đã cài; ước vài phút (Medium).
- **Chi phí:** ước 1-2 giờ CPU hợp lý, kể cả 200 lần hoán vị × 5 lần fit, nếu p tính giải tích. Không dùng API, không dùng GPU.
- Cố định phân vị trên dev và không tính lại: tốt.
- Bắt buộc lặp lại trong tài khoản trước khi viết thành hướng dẫn: hướng đúng. Vấn đề chỉ là lực (P3).

---

## Lưu ý thêm

`caption_chars` và `caption_generic_tags` có thể đã bị sửa sau khi đăng, và followers không rõ ghi lúc nào. Nên đưa cả hai vào phần hạn chế của báo cáo.

## File liên quan

- e:\Work\short-video-virality\reports\practical_ranges_plan.md
- e:\Work\short-video-virality\src\labeling\expected_label.py (dòng 60-90, chặn đọc holdout)
- e:\Work\short-video-virality\src\labeling\acc_label.py (AccLabeler, `TOP`, `within_account_top`)
- e:\Work\short-video-virality\src\extract\audio.py (dòng 96-103, `tempo_peak_ratio`)
- e:\Work\short-video-virality\data\results\p3_holdout_pred.parquet
- e:\Work\short-video-virality\data\results\h1_oof.parquet
- e:\Work\short-video-virality\data\labels_tiktok_self\labels.parquet
- e:\Work\short-video-virality\reports\t3_features.md (dòng 70, form theo Haiku v6)

Ghi nhớ của tôi: e:\Work\short-video-virality\.claude\agent-memory\plan-reviewer\practical-ranges-review-facts.md
