> Lưu nguyên văn từ báo cáo của `plan-reviewer` (2026-12-05). Agent không có quyền ghi file nên coordinator chép lại; nội dung không sửa.
> Số dòng nhắc trong bài là số dòng của bản nháp trước khi sửa. Các mục P1-P3, N1-N9 đã áp dụng vào `reports/p3_final_plan.md`.

# Rà soát `reports/p3_final_plan.md` (bản nháp 2026-12-05)

**Kết luận:** có **3 mục phải sửa trước khi khoá**. Không mục nào là rò rỉ thật, nhưng cả ba đều liên quan đến quy tắc "một lần" và danh sách API chạy một lần. Phần H3 và phép tính MDE về cơ bản ổn.

## Số liệu đã đối chiếu với dữ liệu thật
- `split.parquet`:
  - dev: 3.400 bài / 2.968 user (267 user có hơn 1 bài, nhiều nhất 12);
  - holdout: 539 bài / 520 user (nhiều nhất 3 bài/user);
  - excluded: 61 bài / 58 user;
  - mốc 2023-07-21. **Khớp.**
- Số bài holdout có ≥ 3 cắt: 341 (`has_cuts` = `n_cuts>=3`, `beat_cut_R` có giá trị ở cả 341). **Khớp.**
- v3 phủ 539/539 holdout; `form`/`intent` không thiếu bài nào. **Khớp.**
- v6 phủ 20/539 holdout. **Khớp**, nhưng chỉ **14** trong 20 bài đó có ≥ 3 cắt (xem P1).
- Tỷ lệ thiếu đặc trưng ở holdout tương đương dev (embedding ASR 21% so với 25%, OCR 22% so với 22%).
- ΔAUC dev +0,1557 [+0,1227; +0,1881] và +0,1282; độ dốc H2 +0,160 [-0,239; +0,586]: **khớp** `p3_h1.md` và `p3_h2.md`.
- MDE: bề rộng CI dev là 0,065, suy ra SE ≈ 0,0166. Nhân √(3.400/539) = 2,51 được SE ≈ 0,042; nhân 2,8 được MDE ≈ 0,12. **Đúng.** Nếu tính theo số user (√(2.968/520) = 2,39) thì MDE ≈ 0,11. Mức tin cậy Low là hợp lý.
- Chi phí: $0,8 / 1.970 ≈ $0,0004/video, khớp với lượt tự thu ($1,23 / 2.812). Lưu ý $0,8 là số ước theo token (PLAN D5), không phải số đã bị tính tiền thật.

## PHẢI SỬA (trước khi khoá)

**P1. Danh sách API sai số lượng: ~321 phải là 327.** (mục 3.4 dòng 79, mục 4 dòng 99, F1 dòng 115)
- 20 bài holdout đã có v6 nằm trong bộ 150 video gán tay. 6 bài trong số đó không có cắt, nên chỉ 14/341 được phủ.
- Checklist C yêu cầu chốt danh sách cuối trước khi xin duyệt.
- Cách sửa: ghi 327 bài, chi phí ≈ $0,13. Ghi luật chọn chính xác cho cờ mới của `vlm_classify`: `split == holdout` & `has_cuts == True` (từ `av_sync`) & chưa có dòng v6 không lỗi. Hiện code chỉ có `--h2-sample` (dev & `has_cuts`). Preflight phải in 327 và 0 yêu cầu thiếu ngữ cảnh.
- Tin cậy: High.

**P2. Khoá kế hoạch chưa khoá được code và dữ liệu đầu vào của lượt mở holdout.** (mục 3.5 dòng 85-93)
- `src/model/p3_holdout.py` chưa tồn tại và sẽ được viết **sau** khi khoá, nên `--plan-locked` hiện chỉ kiểm được hash của file kế hoạch.
- Bộ tự thu đã làm tốt hơn: khoá cả code lẫn file fold.
- Cách sửa: thêm bước "sau chạy thử bằng nhãn giả: critic rà `p3_holdout.py` và kết quả chạy thử → ghi sha256 vào PLAN.md mục 7 trước khi chạy thật" cho các file sau:
  - `p3_holdout.py`, `expected_label.py`, `h1_ablation.py`, `features.py`, `h2_beat.py`, `music_score.py`;
  - `split.parquet`, `model_table.parquet`;
  - file v6 jsonl sau lượt API.

  `--plan-locked` kiểm toàn bộ các hash này.
- Tin cậy: High.

**P3. Quy tắc chống chạy lại còn kẽ hở.** (dòng 89-92)
- (a) Lệnh chỉ từ chối khi file kết quả đã có. Xoá file là chạy lại được.
- (b) "Lỗi kỹ thuật trước khi có kết quả" chưa định nghĩa. Nếu script đã in một vài số rồi mới lỗi, người chạy đã thấy kết quả một phần.
- (c) Lượt chạy thử ghi vào đâu chưa nói. Nếu ghi vào `data/results/p3_holdout_*` thì lượt thật sẽ bị chặn, hoặc người chạy phải xoá file, đúng kẽ hở (a).
- Cách sửa:
  - ghi log lần đọc **trước** khi đọc `popularity`;
  - từ chối chạy nếu log đã có một lần đọc hoàn tất, không chỉ dựa vào file kết quả;
  - không in hay ghi bất kỳ chỉ số nào cho tới khi tính xong toàn bộ, rồi ghi một lượt;
  - "lỗi kỹ thuật" = lỗi xảy ra trước khi tính xong chỉ số đầu tiên;
  - chạy thử ghi vào thư mục riêng (vd. `data/results/dryrun/`) và không gọi `load_base(with_label=True)`.
- Tin cậy: High.

## NÊN SỬA

**N1. Fit trên toàn dev mâu thuẫn chữ với `p2_expected_label.md` dòng 130** ("Không fit trên toàn bộ dev hay trên tập giữ lại"). (mục 3.2)
- Về logic thì nhất quán với cách đánh giá H1 trên dev: train = toàn dev, test = holdout, giống fold train/test; ngưỡng tính trên phần train; PCA và danh sách bỏ gần hằng đều đã tính trên dev.
- Cách sửa: ghi rõ đây là ngoại lệ có chủ đích, nêu đủ bốn điểm trên. Ghi thêm: dev được đánh giá bằng AUC gộp OOF của 5 mô hình với 5 ngưỡng, còn holdout dùng 1 mô hình và 1 ngưỡng, nên so ΔAUC dev với holdout chỉ mang tính tham khảo.
- Tin cậy: High.

**N2. Tỷ lệ dương của holdout dưới ngưỡng dev có thể lệch xa 20%.** (dòng 72)
- Holdout có ba điểm khác dev:
  - toàn bộ là user mới;
  - `post_day` nằm ngoài khoảng dev (hệ số ngày đăng tuyến tính phải ngoại suy khoảng 6 tuần);
  - bài cuối kỳ có thể có thời gian tích luỹ `popularity` ngắn hơn.
- AUC không phụ thuộc tỷ lệ cơ sở, nhưng nhãn sẽ đo một phân vị khác của z. Nếu số bài dương ít (dưới khoảng 40) thì CI phình ra.
- Cách sửa: ghi trước hai điều.
  - Kết luận chính luôn dùng ngưỡng dev.
  - Độ nhạy cam kết: ΔAUC với ngưỡng top 20% của z tính **trong** holdout. Cách này hợp lệ vì đã ghi trước và vẫn là một lần mở. Báo kèm số bài dương.
- Tin cậy: Medium.

**N3. Còn một nhánh mở: thêm quốc gia vào biến kiểm soát.**
- PLAN.md mục 7, việc tiếp mục 2 vẫn để ngỏ ("quốc gia một mình +0,041").
- Mục 1 của kế hoạch chốt biến kiểm soát nhưng không nhắc đến câu hỏi này.
- Cách sửa: ghi rõ "không thêm quốc gia; câu hỏi đóng lại, có thể làm sau dưới dạng khám phá trên dev".
- Tin cậy: High.

**N4. H2 trên holdout thiếu bản không thời lượng.** (mục 3.4)
- CLAUDE.md mục 6 và PLAN.md Bước 3 mục 6 yêu cầu mọi kết quả có/không thời lượng.
- Cách sửa: thêm `z_nodur ~ beat_cut_R*M + cut_rate*M` như `h2_beat.py`.
- Cũng nên ghi rõ:
  - OLS **fit lại trên holdout**, không áp hệ số của dev;
  - bài có lỗi Haiku sau 2 lần chạy lại thì M = NaN và bị bỏ (báo số bài bị bỏ);
  - holdout có khoảng 1 bài/user nên bootstrap theo user gần tương đương bootstrap theo bài.
- Tin cậy: High.

**N5. Sau khi mở holdout chưa có câu cấm dùng thêm.**
- Cách sửa: ghi "`popularity` của holdout chỉ dùng cho các phân tích ở mục 3.3-3.4 và các độ nhạy đã ghi. Mọi dùng sau đó (H3, caption, so sánh bộ tự thu) ghi là hậu kiểm, không có tiêu chí."
- Bảng cấu hình phụ (mục 3.2) cũng ghi rõ: chỉ báo ΔAUC và CI, không gắn nhãn "đạt".
- Tin cậy: Medium.

**N6. Cách chọn của H3 nên chốt nốt.** (mục 2)
- (a) Nếu tổng tầm quan trọng của 6 nhóm nội dung trên một bài bằng 0 thì share không xác định. Ghi rõ: bỏ bài đó và báo số bài bị bỏ.
- (b) Ghi rõ là trung bình các tỷ lệ theo bài, không phải tỷ lệ của các trung bình. Ghi TreeExplainer với `feature_perturbation` mặc định (`tree_path_dependent`), đầu ra raw/log-odds.
- (c) Kiểm tra lặp lại: mô hình `all` fit lại cho H3 phải cho dự đoán OOF trùng `data/results/h1_oof.parquet`.
- (d) Kruskal-Wallis giả định các bài độc lập. Dev có 267 user nhiều bài nên p hơi lạc quan; ghi vào hạn chế. Với n = 3.400, khác biệt rất nhỏ cũng có q < 0,05, nên ghi trước cách đọc ε² (vd. < 0,01 = không đáng kể).
- (e) Bootstrap CI theo user: ghi rõ là rút user, rồi tính trung bình share theo loại trên mọi bài của các user được rút.
- Họ kiểm định gồm 12 giá trị p, BH, chỉ bản có thời lượng: đã rõ.
- Cỡ nhóm nhỏ nhất ổn (performance 387, personal 490).
- Tin cậy: Medium.

**N7. Mục 0 cần ghi chính xác hơn.**
- (a) `load_base(with_label=True)` nạp **toàn bộ** file popularity, kể cả holdout, vào bộ nhớ rồi mới lọc dev. Việc này xảy ra ở `expected_label.main`, `smp_dev` (`h1_ablation`, `h2_beat`, `t3_compare`) và `caption_check.load_dev`. Vì vậy nên viết "đã nạp rồi bỏ, chưa in/ghi/thống kê" thay cho "chưa đọc".
  - Nên sửa `load_base` để bỏ dòng holdout ngay khi đọc, và chỉ cho `p3_holdout` đọc holdout qua một hàm riêng.
- (b) 20 bài holdout nằm trong bộ 150 video gán tay (`annotation_sheet.csv`). Long đã xem 20 video này nhưng không xem `popularity`. Nên ghi vào mục 0.
- Tin cậy: High.

**N8. Mục 4 dòng 103 tả sai đầu vào của Haiku.**
- Kế hoạch ghi Haiku thấy "khung hình, âm thanh và caption". Thực tế Haiku nhận 8 khung hình cùng caption, lời ASR, chữ OCR và các số đo (thời lượng, số cắt, tỷ lệ lời nói, `tempo_strength`); **không** nhận âm thanh (`vlm_classify.user_text`).
- Không có số nào liên quan đến `popularity`, nên kết luận "không rò rỉ" vẫn đúng.
- Tin cậy: High.

**N9. Ghi thêm vào file v6 dùng chung của SMP.**
- Checklist C đạt (cùng bộ dữ liệu). `h2_beat` merge `how="left"` trên các dòng dev nên H2 dev không đổi.
- Cách sửa: sao lưu file v6 vào `logs/*.bak` trước khi chạy, ghi sha256 trước và sau.
- Tin cậy: Medium.

## GHI CHÚ / ỔN
- **Không thấy đường rò rỉ từ holdout:**
  - không có user trùng, thứ tự thời gian nghiêm ngặt;
  - nhãn, PCA và danh sách bỏ gần hằng đều tính trên dev;
  - H3 chỉ chạy trên dev;
  - lượt API chạy trước khi mở holdout và không có `popularity` trong đầu vào.
- Thứ tự H3 → API → chạy thử → mở holdout hợp lý.
- F2 (H3 chỉ trên dev): đồng ý.
- Tiêu chí H1 trên holdout cụ thể (CI không chứa 0 và ≥ 0,01). Câu "loại trừ được ΔAUC > cận trên" là cách viết đúng khi không phát hiện.
- PLAN.md mục 7 vẫn ghi "TẠM DỪNG phân tích trên SMP". Kế hoạch nên dẫn quyết định Long tiếp tục ngày 2026-12-05.
- shap 0.51.0 đã cài và đã ghim; H3 chạy trên CPU, không cần GPU.

## File liên quan
- `e:\Work\short-video-virality\reports\p3_final_plan.md`
- `e:\Work\short-video-virality\reports\p2_expected_label.md`
- `e:\Work\short-video-virality\src\labeling\expected_label.py`
- `e:\Work\short-video-virality\src\model\label_source.py`
- `e:\Work\short-video-virality\src\labeling\vlm_classify.py`
- `e:\Work\short-video-virality\src\model\h2_beat.py`
- `e:\Work\short-video-virality\data\labels\split.parquet`
- `e:\Work\short-video-virality\data\labels\vlm\claude__claude-haiku-5-5__v6.jsonl`
- `e:\Work\short-video-virality\annotation\annotation_sheet.csv`
