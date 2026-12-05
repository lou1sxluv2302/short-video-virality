# Kế hoạch ghi trước - phần cuối P3 trên SMP: H3 (khám phá) và mở tập giữ lại (một lần)

Soạn: 2026-12-05. Sửa cùng ngày theo rà soát `plan-reviewer`: P1-P3, N1-N9 (toàn văn rà soát: `reports/p3_final_plan_review.md`).

**Long quyết định 2026-12-05:** tiếp tục SMP, thôi tạm dừng (`PLAN.md` mục 7), để hoàn tất P3. Duyệt F1, F2 (mục 6).

**Trạng thái: khoá 1 ngày 2026-12-05** (sha256 ở `PLAN.md` mục 7). Khoá hai bước (mục 3.5):
- **Khoá 1:** sha256 của file này, trước mọi việc ở mục 2-4.
- **Khoá 2:** sha256 của code và dữ liệu đầu vào, trước khi đọc `popularity` thật của tập giữ lại.

Thay đổi sau khoá 1 chỉ bằng phụ lục có ngày trong file riêng `reports/p3_final_plan_appendix.md`.

Liên quan:
- `PLAN.md`: mục 1 (H1-H3), 1.1 (H2), 3 Bước 3 (mục 5 là H3, mục 7 là tập giữ lại);
- `reports/p2_expected_label.md` (chia dữ liệu, nhãn);
- `reports/p3_features.md`, `p3_h1.md`, `p3_h2.md`, `p3_caption_check.md`;
- `WORKFLOW.md` checklist C (API) và E (phân tích).

## 0. Đã xem gì trước khi ghi
- **Tập phát triển:** 3.400 bài / 2.968 user (267 user có > 1 bài). Đã xem kết quả H1, H2, kiểm tra caption, kiểm chứng beat. Đã xem kết quả bộ tự thu (`t3_*.md`).
- **Tập giữ lại:** 539 bài / 520 user (tối đa 3 bài/user), mốc 2023-07-21. Đã biết:
  - số bài có ≥ 3 cắt: 341;
  - độ phủ Haiku: v3 539/539; v6 20/539, chỉ 14 bài trong đó có ≥ 3 cắt;
  - tỷ lệ thiếu đặc trưng tương đương dev.
- **`popularity` của tập giữ lại:** đã **nạp vào bộ nhớ rồi bỏ ngay**, chưa in, ghi hay thống kê. Cụ thể:
  - `load_base(with_label=True)` đọc cả file popularity rồi mới lọc dev, ở `expected_label.main`, `smp_dev` (`h1_ablation`, `h2_beat`, `t3_compare`) và `caption_check.load_dev`;
  - sẽ sửa `load_base` để bỏ dòng holdout ngay khi đọc (mục 3.5).
- **20 bài tập giữ lại nằm trong bộ 150 video Long gán tay.** Long đã xem các video này, nhưng không xem `popularity`.
- **Chưa chạy H3** dưới bất kỳ dạng nào.

## 1. Mô hình được chốt (không đổi gì so với tập phát triển)
- **H1:**
  - Đặc trưng: đúng danh sách `p3_features.md`, đã bỏ đặc trưng gần hằng tính trên dev (`has_audio`, `is_silent`, `caption_emojis`). Bỏ `suggested_words` vì nghi rò rỉ.
  - Embedding: PCA(16), fit trên dev.
  - LightGBM: `LGB_PARAMS` như `h1_ablation.py`, seed 42.
  - Biến kiểm soát: log(followers), ngày đăng, log(thời lượng). Bản không thời lượng bỏ log(thời lượng).
  - Nhãn: `ExpectedLabeler` spline + độ phân tán, top 20%.
- **H2:** đúng `PLAN.md` 1.1: z ~ `beat_cut_R` × M + log(thời lượng) × M + `cut_rate` × M, OLS; kết luận theo độ dốc tại M = 1.
- **Không tinh chỉnh, không chọn lại đặc trưng.**
- **Không thêm quốc gia vào biến kiểm soát (N3).** Câu hỏi mở ở `PLAN.md` mục 7 khép lại ở đây; nếu làm sau thì chỉ là khám phá trên dev.
- Tập giữ lại chỉ dùng để đánh giá.

## 2. H3 - khám phá, chỉ trên tập phát triển
**Câu hỏi.** Mô hình dựa vào nhóm đặc trưng nào nhiều hơn ở từng dạng video?
- Trục hình thức: 5 nhóm.
- Trục ý định: 4 nhóm.
- Cả hai trục lấy từ Haiku v3, cột `form`/`intent` trong `model_table.parquet`, đủ 3.400/3.400. Nhóm nhỏ nhất: performance 387, personal 490.

**Cách tính.**
1. Trong mỗi fold dev (cột `fold` của `split.parquet`, 5 fold theo user):
   - fit nhãn trên phần train (bản có thời lượng);
   - fit mô hình `all` (biến kiểm soát + 6 nhóm);
   - tính SHAP cho các bài ở fold test: `shap.TreeExplainer`, `feature_perturbation` mặc định (`tree_path_dependent`), đầu ra thang log-odds (raw).
   - **Kiểm tra lặp lại:** dự đoán OOF của mô hình này phải trùng `data/results/h1_oof.parquet` (cột `all`, bản có thời lượng).
2. **Tầm quan trọng nhóm trên mỗi bài:** imp_g = Σ |SHAP| các đặc trưng của nhóm g. Các PC embedding tính vào nhóm của chúng; biến kiểm soát là nhóm riêng.
3. **Tỷ phần nội dung:** share_g = imp_g / Σ imp của 6 nhóm nội dung. Nếu tổng bằng 0 thì bỏ bài đó và báo số bài bị bỏ. Thống kê theo loại là **trung bình các tỷ phần theo bài**, không phải tỷ phần của các trung bình.
4. **Kiểm định:** với mỗi nhóm nội dung g (6) × mỗi trục (2), chạy Kruskal-Wallis cho share_g giữa các loại → **họ 12 giá trị p**, chỉ tính trên bản có thời lượng.
   - Hiệu chỉnh Benjamini-Hochberg, q < 0,05.
   - Cỡ hiệu ứng ε² = H / (n − 1).
   - **Cách đọc ghi trước:** ε² < 0,01 = không đáng kể dù q < 0,05, vì n = 3.400 làm khác biệt rất nhỏ cũng có ý nghĩa thống kê. 0,01-0,06 = nhỏ; ≥ 0,06 = trung bình trở lên.
5. **Với kiểm định có q < 0,05:** báo cáo trung bình share_g theo loại, kèm CI95% bootstrap theo user (2.000 lần, seed 42; rút user, rồi tính trung bình share theo loại trên mọi bài của các user được rút). Nêu loại cao nhất và thấp nhất.
6. **Mô tả:**
   - Heatmap trung bình share_g theo (loại × nhóm) cho hai trục.
   - Bảng trung bình |SHAP| của biến kiểm soát theo loại.
   - Bản không thời lượng: cùng cách, chỉ mô tả.

**Diễn giải (ghi trước).**
- Khác biệt tỷ phần SHAP chỉ cho biết mô hình **dựa vào** nhóm nào ở dạng nào. Nó có thể đến từ phân phối đặc trưng khác nhau giữa các dạng, không nhất thiết từ "ngữ pháp" khác nhau.
- Đây là khám phá: không có tiêu chí "đạt", không viết thành phát hiện xác nhận, không dùng H3 để sửa mô hình.
- **Hạn chế:**
  - Kruskal-Wallis giả định các bài độc lập, trong khi 267 user có > 1 bài, nên p hơi lạc quan.
  - Trục ý định chỉ suy từ nhãn cũ.

## 3. Mở tập giữ lại - một lần

### 3.1. Dữ liệu
- **Tập giữ lại:** 539 bài, gồm các bài đăng sau mốc phân vị 85% thời gian của những user **chưa từng đăng** trước mốc. User không trùng với dev; thứ tự thời gian nghiêm ngặt.
- **Bỏ ra:** 61 bài "excluded" không dùng.

### 3.2. Fit cuối (ngoại lệ có chủ đích, N1)
`p2_expected_label.md` ghi "không fit trên toàn bộ dev". Câu đó áp dụng cho đánh giá CV trên dev. Ở đây tập giữ lại đóng vai fold test và toàn bộ dev đóng vai fold train, nên vẫn đúng logic "fit trên train, đánh giá trên test".

Trên toàn bộ 3.400 bài dev:
- `ExpectedLabeler` (có / không thời lượng) fit trên dev → nhãn và z cho dev và tập giữ lại. Ngưỡng là phân vị 80% của z trên dev.
- PCA(16) fit trên dev. Danh sách bỏ gần hằng như trên dev.
- Mô hình `baseline` và `all` (LightGBM, tham số cố định) train trên dev.
- **Bảng cấu hình phụ** (thêm / bỏ từng nhóm, chỉ nội dung) train cùng lượt. Chỉ báo ΔAUC và CI, không gắn nhãn "đạt".

**So sánh dev với tập giữ lại chỉ mang tính tham khảo.** Dev được đánh giá bằng AUC gộp OOF của 5 mô hình với 5 ngưỡng; tập giữ lại dùng 1 mô hình và 1 ngưỡng.

### 3.3. H1 trên tập giữ lại (xác nhận)
- **Thước đo:** ΔAUC = AUC(all) - AUC(baseline) trên 539 bài; CI95% bootstrap cặp theo user, 2.000 lần, seed 42.
- **"Lặp lại trên tập giữ lại"** = CI95% không chứa 0 **và** ΔAUC ≥ 0,01. Dương nhưng < 0,01 = tín hiệu yếu.
- **Kết luận chính** theo bản có thời lượng và **ngưỡng dev**.
- **Báo cáo thêm:**
  - ước lượng dev (+0,156 có thời lượng, +0,128 không) có nằm trong CI của tập giữ lại không;
  - tỷ lệ và số nhãn dương của tập giữ lại.
- **Độ nhạy cam kết (N2):** ΔAUC với ngưỡng top 20% của z tính **trong** tập giữ lại, báo kèm số bài dương. Lý do: tập giữ lại toàn user mới, ngày đăng nằm ngoài khoảng dev (hệ số ngày đăng phải ngoại suy ~6 tuần), và bài cuối kỳ có thể chưa tích luỹ đủ `popularity`. Vì vậy tỷ lệ dương dưới ngưỡng dev có thể lệch xa 20%.
- **Lực (ước trước, Low):** SE(ΔAUC) dev ≈ 0,0166 → tập giữ lại ≈ 0,042 → **MDE ≈ 0,11-0,12**.
  - Hiệu ứng cỡ dev (+0,156) đủ lực để phát hiện.
  - Nếu không phát hiện: viết "loại trừ được ΔAUC > [cận trên]", không viết "không lặp lại".
- Chạy cả bản có và không thời lượng.

### 3.4. H2 trên tập giữ lại (phụ, lực thấp)
- **Mẫu:** 341 bài có ≥ 3 cắt. z từ labeler fit trên dev. M = (H + R) / 2. Bài có lỗi Haiku sau 2 lần chạy lại → M = NaN, bị bỏ, báo số bài bị bỏ.
- **Mô hình:** OLS **fit lại trên tập giữ lại** (không dùng hệ số của dev). Độ dốc `beat_cut_R` tại M = 1, CI bootstrap theo user (2.000, seed 42). Tập giữ lại có ~1 bài/user nên bootstrap theo user gần bằng theo bài.
- **Bản không thời lượng (N4):** `z_nodur ~ beat_cut_R*M + cut_rate*M` như `h2_beat.py`.
- **Độ nhạy:** M = R (chỉ quy tắc đặc trưng).
- **Diễn giải:** chỉ hướng và CI; không kết luận xác nhận hay bác bỏ.

### 3.5. Quy tắc một lần (P2, P3, N5, N7)
1. **Sửa `load_base` trước khoá 2:** dòng holdout bị bỏ ngay khi đọc file popularity. Chỉ `p3_holdout` đọc `popularity` holdout, qua một hàm riêng. Sau khi sửa, kiểm tra hồi quy: các report và CSV của SMP dev phải giống từng byte.
2. **Chạy thử bằng nhãn giả:**
   - `popularity` giả (ngẫu nhiên, seed 42), không gọi hàm đọc `popularity` holdout thật;
   - ghi vào thư mục riêng `data/results/dryrun/`.
3. **Critic rà** `p3_holdout.py` và kết quả chạy thử.
4. **Khoá 2:** ghi sha256 vào `PLAN.md` mục 7 cho các file sau. `--plan-locked` kiểm **tất cả** trước khi chạy thật.
   - code: `p3_holdout.py`, `expected_label.py`, `h1_ablation.py`, `features.py`, `h2_beat.py`, `music_score.py`, `label_source.py`;
   - dữ liệu: `split.parquet`, `model_table.parquet`, file v6 jsonl (sau lượt API).
5. **Chạy thật, một lệnh** (`-m src.model.p3_holdout --plan-locked`):
   - ghi một dòng "bắt đầu đọc" vào log mở holdout (`logs/p3_holdout_reads.jsonl`) **trước** khi đọc `popularity`;
   - tính **toàn bộ** chỉ số trong bộ nhớ, không in hay ghi số nào giữa chừng;
   - ghi kết quả một lượt, rồi ghi dòng "hoàn tất" vào log.
6. **Chống chạy lại:** lệnh từ chối nếu log đã có một lần "hoàn tất", bất kể file kết quả còn hay không. Chỉ được sinh lại báo cáo từ file kết quả (`--report-only`).
7. **"Lỗi kỹ thuật"** = lỗi xảy ra trước khi tính xong chỉ số đầu tiên. Chỉ trường hợp này được chạy lại, và phải ghi phụ lục.
8. **Sau khi mở:** `popularity` holdout chỉ dùng cho mục 3.3-3.4 và các độ nhạy đã ghi. Mọi dùng sau đó (H3, caption, so sánh bộ tự thu...) ghi là **hậu kiểm**, không có tiêu chí.

**Thứ tự chung:** khoá 1 → H3 (dev) → lượt API Haiku v6 → sửa `load_base` + hồi quy → chạy thử → critic → khoá 2 → mở tập giữ lại.

## 4. Lượt API (Long duyệt F1 2026-12-05 - checklist C)
| Mục | Giá trị |
|---|---|
| Model | `claude-haiku-5-5`, prompt **v6** (đúng bản đã dùng cho dev, không sửa prompt) |
| Danh sách (chốt) | **327 bài**: `split == holdout` & `has_cuts == True` (từ `av_sync`) & chưa có dòng v6 không lỗi. Preflight phải in đúng 327 và 0 yêu cầu thiếu ngữ cảnh. Nếu khác 327 thì dừng và tìm nguyên nhân trước khi gọi API |
| Chi phí ước | ≈ $0,13 (327 × ~$0,0004; mức ước theo token của lượt v6 trên SMP, khớp lượt tự thu $1,23 / 2.812) |
| Trần ngân sách | Long 2026-12-05: tổng API cả ngày ≤ **$5**. Dừng nếu chi phí thực tế của lô đầu cho thấy tổng có thể vượt |
| Ghi vào | `data/labels/vlm/claude__claude-haiku-5-5__v6.jsonl` (cùng file SMP, chạy tiếp được). **Sao lưu** vào `logs/` trước; ghi sha256 trước và sau. `h2_beat` merge left trên dev nên H2 dev không đổi |
| Cách chạy | Thêm cờ chọn đúng luật trên vào `vlm_classify`; `--preflight` trên mọi bài; `--dry-run` 1 yêu cầu; lô đầu ~20 bài là một phần của chính lượt chạy; chỉ chạy lại bài lỗi kỹ thuật, tối đa 2 lần |
| Rò rỉ | Haiku nhận 8 khung hình cùng caption, lời ASR, chữ OCR và các số đo (thời lượng, số cắt, tỷ lệ lời nói, `tempo_strength`). **Không** nhận âm thanh, và không có gì liên quan `popularity`. Chạy **trước** khi mở tập giữ lại |

## 5. Sản phẩm
- `reports/p3_h3.md` (khám phá);
- `reports/p3_holdout.md` (H1 xác nhận, H2 phụ);
- `reports/p3_results.md`: tổng hợp H1-H3 + tập giữ lại, sinh tự động. Đây là điều kiện "Xong khi" của `PLAN.md` Bước 3.

Mọi số do script sinh. Diễn giải theo hướng tương quan, gắn mức tin cậy.

## 6. Quyết định (Long duyệt 2026-12-05)
| # | Câu hỏi | Quyết định |
|---|---|---|
| F1 | Lượt API Haiku v6 cho bài tập giữ lại có ≥ 3 cắt (chốt 327 bài, ≈ $0,13) | **Duyệt**. Chạy một lần theo mục 4 |
| F2 | H3 chỉ chạy trên tập phát triển | **Có** |
