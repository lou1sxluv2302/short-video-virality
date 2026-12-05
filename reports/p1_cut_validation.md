# P1 - Kiểm chứng phát hiện cắt

Ngày tạo: 2026-12-05. Sinh tự động bởi `python -m src.labeling.validate_cuts`, không sửa tay. Powered by SMP Challenge.

So sánh số cắt trong **15 giây đầu** (hoặc cả video nếu ngắn hơn) giữa đếm tay (`so_cat_15s_dau`) và bộ phát hiện tự động (`src/extract/visual.py`, ratio = 3.0, min_score = 15.0, min_shot = 0.2 s). Video chỉ ghi theo số thứ tự `stt` trong bảng gán nhãn. Mục 1-6 và 8 dùng **vòng 1** (#1-#40, có video đếm quá 15 s); mục 7 là **vòng 2 đếm mù**, là ước lượng chính.

## 1. Độ phủ

| Chỉ số | Giá trị |
|---|---|
| Video cần đếm cắt | 40 |
| Đã đếm tay | 40/40 (100.0%) |
| Dùng trong so sánh (có file đặc trưng) | 40 |
| Tổng số cắt: tay / máy | 142 / 126 |

## 2. Mức khớp số cắt

Sai lệch = máy - tay. Dương là máy đếm thừa, âm là máy đếm thiếu. CI95% bằng bootstrap 2,000 lần, seed 42.

| Chỉ số | Giá trị | CI95% |
|---|---|---|
| Sai số tuyệt đối trung bình (MAE, số cắt) | 3.00 | [1.70; 4.50] |
| Sai số tuyệt đối trung vị | 1.00 |  |
| Sai lệch trung bình (bias) | -0.40 | [-2.05; 1.23] |
| Spearman ρ (tay vs máy) | 0.68 | [0.47; 0.84] |
| Khớp chính xác | 16/40 (40.0%) |  |
| Lệch ≤ 1 cắt | 24/40 (60.0%) |  |
| Lệch ≤ max(1; 20% số cắt tay) | 24/40 (60.0%) |  |
| Máy đếm thừa / đúng / thiếu | 12 / 16 / 12 |  |
| Tỷ lệ máy/tay trung vị (video có ≥ 1 cắt tay) | 0.73 |  |

## 3. Khớp cờ `has_cuts` (≥ 3 cắt trong cửa sổ)

Ghi chú: `has_cuts` thật trong av_sync tính trên cả video, ở đây chỉ xét cửa sổ đầu để so được với đếm tay.

|  | Máy < 3 | Máy ≥ 3 |
|---|---|---|
| Tay < 3 | 21 | 6 |
| Tay ≥ 3 | 1 | 12 |

Cohen's κ = 0.64.

## 4. Độ nhạy theo ngưỡng (chỉ để chẩn đoán)

Chạy lại `detect_cuts` trên điểm thay đổi frame đã lưu với các ngưỡng khác. **Cảnh báo:** chọn ngưỡng tốt nhất trên chính các video này sẽ làm kết quả lạc quan quá mức. Nếu đổi ngưỡng, cần kiểm chứng lại trên một nhóm video đếm tay khác. Dòng **in đậm** là ngưỡng đang dùng.

| ratio | min_score | MAE | Bias | Spearman ρ | Lệch ≤ 20% |
|---|---|---|---|---|---|
| 2 | 8 | 3.50 | 0.45 | 0.55 | 48% |
| 2 | 10 | 3.23 | 0.12 | 0.62 | 50% |
| 2 | 15 | 3.20 | -0.05 | 0.65 | 52% |
| 2 | 20 | 3.17 | -0.28 | 0.66 | 55% |
| 2 | 30 | 3.12 | -0.78 | 0.64 | 60% |
| 2.5 | 8 | 3.12 | -0.03 | 0.61 | 55% |
| 2.5 | 10 | 2.98 | -0.17 | 0.66 | 55% |
| 2.5 | 15 | 2.98 | -0.33 | 0.68 | 60% |
| 2.5 | 20 | 2.98 | -0.53 | 0.69 | 62% |
| 2.5 | 30 | 2.98 | -0.97 | 0.68 | 65% |
| 3 | 8 | 3.05 | -0.25 | 0.64 | 57% |
| 3 | 10 | 2.98 | -0.33 | 0.68 | 60% |
| **3** | **15** | **3.00** | **-0.40** | **0.68** | **60%** |
| 3 | 20 | 2.95 | -0.55 | 0.70 | 62% |
| 3 | 30 | 2.95 | -1.00 | 0.69 | 65% |
| 4 | 8 | 3.02 | -0.47 | 0.65 | 60% |
| 4 | 10 | 2.95 | -0.55 | 0.69 | 60% |
| 4 | 15 | 2.92 | -0.57 | 0.70 | 60% |
| 4 | 20 | 2.88 | -0.68 | 0.71 | 62% |
| 4 | 30 | 2.88 | -1.07 | 0.70 | 65% |

## 5. Video lệch nhiều (nên xem lại)

Lệch > max(2; 30% số cắt tay). Có thể do máy (flash, chuyển cảnh mờ, chuyển động nhanh) hoặc do đếm tay. Xem lại trên trang gán nhãn theo `stt`; thời điểm máy phát hiện cắt nằm trong `data/labels/cut_validation.csv`.

12 video lệch nhiều: máy đếm nhiều hơn tay 6, ít hơn 6; lệch tuyệt đối trung vị 8.00 cắt, lớn nhất 16. Bảng theo từng video chỉ in khi chạy với `--per-video` (xem lại nội bộ; nhãn tay của từng video SMP là dẫn xuất, không công bố).

## 6. Cắt theo beat: tay vs máy (mô tả)

Máy: "khoá pha" = `beat_cut_p` < 0,05 trên cả video; "không đủ cắt" = `has_cuts` sai. Mẫu nhỏ, chỉ để xem hướng, không kiểm định.

| Tay | n | Máy: không đủ cắt | Máy: khoá pha | Máy: không khoá pha | R_excess trung vị |
|---|---|---|---|---|---|
| co | 1 | 0 | 0 | 1 | -0.08 |
| mot_phan | 3 | 0 | 2 | 1 | 0.37 |
| khong | 11 | 0 | 2 | 9 | 0.05 |
| na | 25 | 17 | 3 | 5 | 0.16 |

## 7. Vòng 2: đếm mù có ghi thời điểm

20 video chọn ngẫu nhiên trong #41-#150, phân tầng theo số cắt máy (10 video ≥ 3, 10 video < 3; người gán không biết). Người gán đếm **mù** (không thấy kết quả máy), nút "+1" bị khoá sau 15 s. Đây là ước lượng chính về chất lượng bộ phát hiện cắt (theo số lượng). Do phân tầng, các chỉ số không có trọng số không đại diện chính xác cho toàn bộ dữ liệu.

| Chỉ số (số lượng) | Giá trị |
|---|---|
| Video đã đếm | 20/20 |
| Tổng số cắt: tay / máy | 66 / 68 |
| MAE (số cắt) | 1.10 |
| Bias (máy - tay) | 0.10 |
| Spearman ρ | 0.81 |
| Khớp chính xác | 11/20 (55.0%) |
| Lệch ≤ 1 cắt | 13/20 (65.0%) |
| Cohen's κ (≥ 3 cắt) | 0.70 |

### Theo thời điểm (precision/recall)

Một lần bấm khớp một cắt của máy nếu cắt nằm trong [bấm - 0.8 s; bấm + 0.2 s] (thời gian video; người bấm thường trễ sau cắt). Precision = cắt máy khớp / tổng cắt máy; recall = lần bấm khớp / tổng lần bấm. Chỉ dùng video có số lần bấm bằng số đếm và các lần bấm không dồn vào một thời điểm (dấu hiệu bấm khi video dừng). Bỏ 12 video (stt 46, 48, 51, 55, 58, 62, 84, 99, 105, 107, 118, 141). Còn 8 video.

| Cửa sổ khớp (s) | Cắt máy khớp | Precision | Lần bấm khớp | Recall | Độ trễ bấm trung vị (ms) |
|---|---|---|---|---|---|
| [-0.5; +0.2] | 0/6 | 0.00 | 0/1 | 0.00 | n/a |
| **[-0.8; +0.2]** | **0/6** | **0.00** | **0/1** | **0.00** | **n/a** |
| [-1.2; +0.3] | 0/6 | 0.00 | 0/1 | 0.00 | n/a |

Dòng **in đậm** là cửa sổ chính; hai dòng còn lại để xem kết quả có nhạy với cách chọn cửa sổ không.

## 8. Kết quả xem lại các video lệch nhiều (vòng 1)

Trên trang Xem lại, người gán xem quanh từng mốc cắt của máy và chọn đúng/sai, rồi đánh dấu thêm các cắt máy bỏ sót. Số đếm lần đầu ở các mục trên **giữ nguyên**, mục này chỉ bổ sung. Precision = máy đúng / (máy đúng + máy sai); recall = máy đúng / (máy đúng + máy sót).

Lần đầu đếm quá 15 s: có 8, không 2, không nhớ 2 (trên 12 video).

Gộp 12 video đã xem lại: precision = 0.97, recall = 1.00 (77 đúng, 2 sai, 0 sót). Các video này được chọn **vì lệch nhiều**, nên đây là trường hợp xấu nhất, không đại diện cho toàn bộ. **Lưu ý thiên lệch neo:** người xem lại thấy mốc của máy trước khi đánh giá, nên có xu hướng chọn "đúng" và ít tìm cắt bị sót; precision/recall ở đây có thể cao hơn thực tế.

### Mức khớp khi dùng số cắt sau xem lại

Thay số đếm lần đầu bằng "số cắt sau xem lại" cho 12 video trên, giữ nguyên 28 video còn lại.

| Chỉ số | Lần đầu | Sau xem lại |
|---|---|---|
| MAE (số cắt) | 3.00 | 0.50 |
| Bias (máy - tay) | -0.40 | -0.05 |
| Spearman ρ | 0.68 | 0.91 |
| Khớp chính xác | 16/40 (40.0%) | 27/40 (67.5%) |
| Lệch ≤ 1 cắt | 24/40 (60.0%) | 35/40 (87.5%) |
| Cohen's κ (≥ 3 cắt) | 0.64 | 0.95 |

Con số "sau xem lại" lạc quan vì hai lý do: chỉ các video lệch nhiều được sửa, và việc sửa có nhìn mốc của máy. Cần một nhóm video đếm mù mới (đếm đúng 15 s) để có ước lượng không thiên lệch.

## 9. Hạn chế

- Chỉ so **số lượng** cắt, không so **thời điểm**: một lần đếm thừa và một lần đếm thiếu có thể bù nhau. Muốn đo precision/recall cần đánh dấu thời điểm cắt bằng tay.
- Đếm tay do một người làm, chưa đo độ nhất quán giữa người gán hoặc giữa hai lần gán.
- Ngưỡng 15 giây cắt theo thời gian video; cắt đúng ở mốc 15 s có thể bị tính khác nhau.
