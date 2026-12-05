# Phụ lục kế hoạch P3 cuối (sau khoá 1)

Phụ lục của `reports/p3_final_plan.md` (khoá 1 ngày 2026-12-05, sha256 ở `PLAN.md` mục 7). File riêng để không đổi hash kế hoạch; mọi thay đổi sau khoá ghi ở đây, có ngày.

## Phụ lục 1 (2026-12-05): cách đọc khi thực thi H3 (mục 2)

Không đổi phân tích của mục 2. Ghi lại những chỗ kế hoạch chưa nói rõ mà statistician phải chọn khi viết `src/model/p3_h3.py`.

- **Kiểm tra lặp lại:** dự đoán OOF mô hình `all` trùng `data/results/h1_oof.parquet`, chênh lớn nhất 0 (3.400/3.400), cả bản có và không thời lượng.
- **Chạy lại sạch:** lần 2 trùng từng byte lần 1 ở các file kết quả. Bản sao code lúc chạy: `logs/p3_h3_run1_code/`, `logs/p3_h3_run2_code/`.

| # | Chỗ chưa rõ | Cách đọc đã dùng | Quyết lúc nào | Ảnh hưởng |
|---|---|---|---|---|
| 1 | Bản không thời lượng "chỉ mô tả" | Báo share, heatmap, bảng \|SHAP\| kiểm soát và ε² mô tả; không báo p/q, không BH, không kết luận kiểm định | Trước kết quả | Không |
| 2 | Cách rút bootstrap | Mỗi trục một bộ mẫu lại chung cho 6 nhóm (seed 42, 2.000 lần); bỏ lượt rút thiếu hẳn một loại (thực tế 2.000/2.000 dùng được) | Trước kết quả | Không |
| 3 | n trong ε² = H/(n-1) | Số bài sau khi bỏ bài có tổng imp nội dung bằng 0 (thực tế không bỏ bài nào) | Trước kết quả | Không |
| 4 | Nội dung bảng \|SHAP\| biến kiểm soát | Trung bình từng biến, tổng nhóm kiểm soát, tổng 6 nhóm nội dung, tỷ phần kiểm soát, theo loại ở cả hai trục | Trước kết quả | Không |
| 5 | Dung sai kiểm tra lặp lại | 1e-12; bản không thời lượng chỉ cảnh báo nếu lệch | Trước kết quả | Không (chênh 0) |
| 6 | Hạn chế bổ sung | imp_g là tổng \|SHAP\| nên tăng theo số cột của nhóm (3 nhóm có thêm 16 PC embedding) → không đọc mức share giữa các nhóm như thứ hạng; so sánh giữa các loại trong cùng nhóm không bị ảnh hưởng trực tiếp | **Sau kết quả** | Chỉ câu chữ |
| 7 | Ghi chú cỡ mẫu | n = 3.400 nên gần như mọi khác biệt có q < 0,05; chỉ ε² phân biệt đáng kể / không đáng kể | **Sau kết quả** | Chỉ câu chữ |
| 8 | Trình bày | ε² 5 chữ số thập phân (0,00996 không làm tròn thành 0,0100); p rất nhỏ dạng 1,7e-19; heatmap bỏ nhãn trục y panel phải | **Sau kết quả** | Chỉ trình bày; file kết quả trùng byte |

Sửa ngoài module H3: `src/labeling/plan_lock.py` thêm tham số `block=` để đọc khối "KẾ HOẠCH P3 CUỐI - KHOÁ 1"; mặc định giữ khối TikTok, đã kiểm lại 4 hash TikTok vẫn đạt. Bản trước khi sửa: `logs/plan_lock.py.2026-12-05_pre_h3.bak`.

## Phụ lục 2 (2026-12-05): quy tắc mở tập giữ lại và cách đọc khi thực thi (mục 3), ghi trước khoá 2

Ghi **trước khi đọc `popularity` thật của tập giữ lại**. Nguồn: critic rà `p3_holdout.py` trước khoá 2 (A1-A4, B1-B8), statistician sửa và chạy thử bằng nhãn giả.

**Quyết định của Long (2026-12-05).** Định nghĩa mới của "lỗi kỹ thuật", **thay mục 3.5.7**: lỗi xảy ra trước khi ghi xong mọi file kết quả **và** chưa có số nào hiện ra màn hình. Trường hợp này được chạy lại, và phải ghi phụ lục. Lý do: code và dữ liệu đã băm, các bước tất định (seed 42, kiểm lặp lại fold 0 chênh 0), nên chạy lại cho đúng cùng số và không tạo ra lựa chọn mới.

Mọi mục dưới đây quyết **trước khi mở**.

| # | Chỗ chưa rõ | Cách đọc đã dùng | Ảnh hưởng |
|---|---|---|---|
| 1 | `load_base` bỏ dòng nào | Chỉ bỏ dòng holdout ngay sau khi đọc file popularity; giữ excluded (các nơi gọi tự lọc dev). Chỉ `p3_holdout` đọc holdout qua `load_holdout_popularity()`; devcheck báo ERROR nếu file khác gọi | Không (hồi quy trùng byte) |
| 2 | Ngưỡng độ nhạy N2 | `quantile(z_holdout, 0,8)`, cho cả hai bản thời lượng | Không |
| 3 | "CI không chứa 0" | Cận dưới > 0. CI nằm hẳn dưới 0 → "ngược chiều dev", kèm câu "loại trừ được ΔAUC > cận trên" | Câu chữ |
| 4 | MDE | 2,8 × SE bootstrap, chỉ mô tả, không phải lực hậu kiểm. Tham chiếu là mức ước trước 0,11-0,12 | Câu chữ |
| 5 | Bảng cấu hình phụ | +nhóm, all-nhóm (ΔAUC so với all), chỉ nội dung. CSV ghi cả hai ngưỡng, báo cáo in ngưỡng dev. Không gắn nhãn "đạt" | Không |
| 6 | CI cho H2 | Mọi phân tích (chính, không thời lượng, M = R) có CI bootstrap theo user (CI chính) và CI SE cụm; bỏ dòng thiếu như `h2_beat`. Bảng hệ số H2 không có cột p | Không |
| 7 | Mức tin cậy | H1 "lặp lại" → Medium; "lặp lại" nhưng CI của AUC baseline nằm hẳn dưới 0,5 → Low-Medium, nêu lý do; còn lại → Low. H2 luôn Low. Khi hai bản thời lượng cho cách đọc khác nhau: kết luận theo bản có thời lượng, tự nêu chỗ lệch | Câu chữ |
| 8 | Kiểm trước khi đọc nhãn (dừng nếu lệch) | (a) fit cuối trên fold 0 dev trùng `h1_oof` (dung sai 1e-12); (b) R từ `model_table` = R của `music_score`; (c) dự đoán tính lại = `p3_holdout_pred_frozen.parquet` (dung sai 0) | Dừng nếu lệch |
| 9 | File dự đoán holdout | `p3_holdout_pred_frozen.parquet`: chỉ pid và dự đoán, không z, không nhãn; tạo trước khi mở và băm vào khoá 2. `p3_holdout_pred.parquet`: z, nhãn, dự đoán; tạo sau khi mở, là dẫn xuất của `popularity` holdout (dùng sau là hậu kiểm, không commit) | Không |
| 10 | Lỗi kỹ thuật | Theo định nghĩa mới ở trên (thay 3.5.7). Khi lỗi: chỉ in loại lỗi và giai đoạn; traceback ghi vào `logs/p3_holdout_traceback.txt`; nếu đã qua H1 thì lưu kết quả tính dở vào `data/results/p3_holdout_partial.pkl`, không in | Quy tắc chạy lại |
| 11 | Chống chạy lại | Log có "complete" ở bất kỳ đâu → từ chối tuyệt đối. Ngoài ra chỉ xét sự kiện sau "start" cuối: "start" theo sau là error, hoặc không có gì (bị kill, mất điện), là lỗi kỹ thuật, chạy lại chỉ với `--after-technical-error` và ghi phụ lục. Sự kiện `h1_done` (không kèm giá trị) cho biết lần bị ngắt dừng ở đâu | Quy tắc |
| 12 | AUC so với 0,5 (B1) | Báo thêm, chỉ để mô tả, AUC(baseline) - 0,5 và AUC(all) - 0,5, mỗi cái có CI bootstrap theo user. CI baseline nằm hẳn dưới 0,5 → nêu ΔAUC có một phần đến từ baseline (xem mục 7) | Câu chữ |
| 13 | Đối chứng dương `--signal` | Chỉ kiểm luồng dữ liệu và chiều dấu, không phải kiểm lực (tín hiệu cài lấy từ chính mô hình); ngoài phân tích | Không |
| 14 | Câu chữ "user mới" | "user không có bài nào trong mẫu SMP trước mốc (tài khoản có thể đã lâu năm)" | Câu chữ |

**Ngoại suy của nhãn, ước trước khi mở (B3, không dùng `popularity`):**
- Ngày đăng holdout nằm sau ngày dev cuối 0,0-41,2 ngày (trung bình 21,4).
- Phần ngày đăng quy ra đơn vị z: có thời lượng trung bình +0,020, lớn nhất |.| 0,052; không thời lượng trung bình +0,020, lớn nhất |.| 0,050. Dưới mức 0,3 SD critic đề xuất, nên không dự kiến tỷ lệ dương lệch xa 20% vì lý do này.
- log(followers) nằm ngoài khoảng dev: 0/539 bài.
- Hạn chế còn lại: bài cuối kỳ có thể chưa tích luỹ đủ `popularity`, điều này không ước được trước khi mở.

**Những gì đã thấy từ trước (B2).**
- `reports/p0_inventory.md` (P0, trước khi chia dữ liệu) đã in phân vị `popularity` theo quý trên cả 4.000 bài, gồm quý 2023Q3 có holdout. Đó chỉ là phân phối gộp, không có quan hệ đặc trưng - nhãn. Điều này ghi vào hạn chế của báo cáo.
- `data/raw/SMP-Video/video_file/train/metadata.jsonl` cũng chứa cột `popularity`, gồm cả holdout. `p0_benchmark.py` chỉ lấy thời lượng từ file này. devcheck báo WARN cho `p0_benchmark.py` và `p0_inventory.py`. **Không chạy lại `p0_inventory`.**

**Kiểm hiệu chuẩn null (khám phá, không dùng `popularity` thật).** `src/model/p3_null_calibration.py`:
- rút 500 bộ nhãn giả từ z dev, tính ΔAUC trên dự đoán đã đóng băng;
- 200 bộ đầu có thêm bootstrap theo user.

Kết quả ghi ở `data/results/dryrun/null_calibration.*` và trong khối khoá 2 ở `PLAN.md`.

Kết quả kiểm hiệu chuẩn null (2026-12-05, trước khi mở; `data/results/dryrun/null_calibration.json`):

| Bản | ΔAUC trung bình (500 bộ) | SD | AUC baseline trung bình | Tỷ lệ "lặp lại" nhầm (200 bộ) | Tỷ lệ CI chứa 0 |
|---|---|---|---|---|---|
| Có thời lượng | +0,0019 | 0,0436 | 0,4991 | 3,0% | 93,5% |
| Không thời lượng | +0,0012 | 0,0449 | 0,4994 | 3,5% | 94,5% |

Đọc: ΔAUC không lệch dưới nhãn giả, SD khớp SE bootstrap (0,043), tỷ lệ báo nhầm khoảng 3%, bootstrap cặp theo user hiệu chuẩn đúng (tỷ lệ phủ ≈ 95%, sai số mô phỏng ±1,6 điểm %). Mức +0,054 của lượt chạy thử là nhiễu.

**Hai lượt chạy thử cuối** (code sha256 `dc6cc9ff…`, bằng hash trong khoá 2): file dự đoán đóng băng trùng byte giữa hai lượt; kiểm lặp lại đạt; 539 bài / 341 bài có cắt, M thiếu 0.
