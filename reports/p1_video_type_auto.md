# P1 - Phân loại dạng video tự động

Ngày tạo: 2026-12-02. Sinh tự động bởi `python -m src.labeling.classify_video_type evaluate`, không sửa tay. Powered by SMP Challenge.

Chuẩn so sánh: **150 nhãn tay** (dạng chính), gộp theo nhóm phân tích trong `src/labeling/video_type_groups.py`. Chỉ số: accuracy, Cohen's κ, macro-F1 trên 8 nhóm. Mốc tham chiếu: luôn đoán nhóm đông nhất cho κ = 0.

## 1. Phân bố nhãn tay

| Nhóm | n | Tỷ lệ |
|---|---|---|
| showcase | 38 | 25.3% |
| talking | 32 | 21.3% |
| process | 27 | 18.0% |
| moment | 17 | 11.3% |
| transform | 11 | 7.3% |
| performance | 10 | 6.7% |
| montage | 8 | 5.3% |
| other | 7 | 4.7% |

## 2. Kết quả

A = CLIP zero-shot (không dùng nhãn tay; mỗi dạng chi tiết có 3 câu mô tả, chọn dạng điểm cao nhất rồi gộp nhóm). B = hồi quy logistic có học, kiểm định chéo phân tầng 5-fold lặp 5 lần (seed 42); embedding CLIP giảm còn 32 chiều bằng PCA, chuẩn hoá và PCA nằm trong Pipeline (fit trên phần train của từng fold). Với B, cột "khoảng" là min-max qua các lần lặp.

| Cách | Accuracy | κ | Khoảng κ | Macro-F1 |
|---|---|---|---|---|
| A. Zero-shot CLIP B32 | 0.42 | 0.30 |  | 0.30 |
| B. Có học: CLIP B32 | 0.38 | 0.25 | [0.23; 0.27] | 0.30 |
| B. Có học: CLIP + bảng B32 | 0.41 | 0.28 | [0.27; 0.30] | 0.32 |
| B. Có học: CLIP + bảng + text B32 | 0.42 | 0.29 | [0.28; 0.30] | 0.33 |
| A. Zero-shot CLIP L14 | 0.43 | 0.32 |  | 0.32 |
| B. Có học: CLIP L14 | 0.34 | 0.20 | [0.14; 0.26] | 0.26 |
| B. Có học: CLIP + bảng L14 | 0.37 | 0.23 | [0.19; 0.28] | 0.28 |
| B. Có học: CLIP + bảng + text L14 | 0.37 | 0.23 | [0.18; 0.28] | 0.28 |
| B. Có học: chỉ bảng (không CLIP) | 0.41 | 0.30 | [0.23; 0.36] | 0.35 |
| B. Có học: bảng + text (không CLIP) | 0.44 | 0.33 | [0.28; 0.37] | 0.37 |

## 3. Chi tiết mô hình tốt nhất: CLIP + bảng + text B32

Lần lặp đầu tiên của kiểm định chéo. Recall = tỷ lệ video của nhóm được đoán đúng.

| Nhóm | n | Recall |
|---|---|---|
| showcase | 38 | 0.47 |
| talking | 32 | 0.62 |
| process | 27 | 0.44 |
| moment | 17 | 0.18 |
| transform | 11 | 0.36 |
| performance | 10 | 0.30 |
| montage | 8 | 0.25 |
| other | 7 | 0.00 |

Ma trận nhầm lẫn (hàng = nhãn tay, cột = máy):

|  | showcase | talking | process | moment | transform | performance | montage | other |
|---|---|---|---|---|---|---|---|---|
| showcase | 18 | 7 | 5 | 3 | 1 | 0 | 4 | 0 |
| talking | 2 | 20 | 6 | 1 | 1 | 1 | 0 | 1 |
| process | 8 | 4 | 12 | 2 | 0 | 1 | 0 | 0 |
| moment | 6 | 2 | 3 | 3 | 0 | 0 | 0 | 3 |
| transform | 1 | 2 | 1 | 1 | 4 | 0 | 0 | 2 |
| performance | 0 | 6 | 0 | 0 | 1 | 3 | 0 | 0 |
| montage | 4 | 1 | 0 | 1 | 0 | 0 | 2 | 0 |
| other | 0 | 2 | 0 | 2 | 2 | 0 | 1 | 0 |

## 4. Theo độ chắc chắn của nhãn tay

| Nhóm video | n | κ | Accuracy |
|---|---|---|---|
| Độ chắc chắn 2-3 | 133 | 0.28 | 0.41 |
| Độ chắc chắn 1 | 17 | 0.25 | 0.41 |

## 5. Diễn giải và hạn chế

- κ tham khảo (Landis & Koch): 0,41-0,60 trung bình, 0,61-0,80 khá, > 0,80 rất tốt.
- Nhãn tay do một người gán, chưa đo độ nhất quán (sẽ gán lại 30 video); κ máy-người bị chặn trên bởi độ nhất quán đó.
- B học và kiểm định trên cùng 150 video (bằng kiểm định chéo); kết quả trên 4.000 video có thể kém hơn nếu phân bố khác.
- Nhóm nhỏ (performance, montage, other) có ít mẫu nên recall dao động mạnh.
