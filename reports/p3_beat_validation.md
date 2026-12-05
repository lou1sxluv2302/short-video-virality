# A3 - Kiểm chứng thước đo khớp beat bằng nhãn tay (`/beat`)

Sinh tự động bởi `python -m src.labeling.validate_beat`. Đã gán 40/40 video (40 video M = 1, ngoài 150 video cũ; 20 R cũ cao / 20 R cũ thấp; người gán không thấy R).

## 1. Phân bố nhãn theo tầng R cũ

| Nhãn | high | low |
|---|---|---|
| không khớp | 9 | 8 |
| không đánh giá được | 2 | 3 |
| khớp beat | 6 | 2 |
| một phần | 3 | 7 |

## 2. Trung vị từng thước đo theo nhãn

| Thước đo | khớp beat (n=8) | một phần (n=10) | không khớp (n=17) | không đánh giá được (n=5) |
|---|---|---|---|---|
| R cũ | 0.847 | 0.268 | 0.528 | 0.285 |
| R_excess cũ | 0.369 | 0.001 | 0.008 | 0.095 |
| p cũ (thấp = khớp) | 0.033 | 0.450 | 0.435 | 0.248 |
| excess mới (beat) | 0.094 | 0.021 | 0.011 | 0.017 |
| R mới (lưới chỉ từ âm thanh) | 0.438 | 0.167 | 0.232 | 0.124 |
| excess mới (onset mạnh) | 0.062 | -0.034 | -0.018 | -0.044 |
| excess kết hợp | 0.129 | -0.028 | -0.013 | 0.014 |
| p kết hợp (thấp = khớp) | 0.300 | 0.668 | 0.663 | 0.463 |
| **Beat This! excess (chính, tiêu chí ≥ 0,80)** | 0.160 | 0.001 | 0.005 | -0.018 |
| Beat This! R (phụ) | 0.746 | 0.155 | 0.246 | 0.194 |

## 3. AUC: (khớp + một phần) so với không khớp

n = 35 (18 dương). Bỏ "không đánh giá được". AUC 0,5 = không phân biệt được.

| Thước đo | n | AUC |
|---|---|---|
| R cũ | 35 | 0.58 |
| R_excess cũ | 35 | 0.60 |
| p cũ (thấp = khớp) | 35 | 0.61 |
| excess mới (beat) | 35 | 0.57 |
| R mới (lưới chỉ từ âm thanh) | 35 | 0.53 |
| excess mới (onset mạnh) | 35 | 0.49 |
| excess kết hợp | 35 | 0.55 |
| p kết hợp (thấp = khớp) | 35 | 0.59 |
| **Beat This! excess (chính, tiêu chí ≥ 0,80)** | 35 | 0.58 |
| Beat This! R (phụ) | 34 | 0.55 |

## 3b. Phân tích phụ: khớp beat so với không khớp (bỏ "một phần")

Thêm sau khi xem bảng mục 2 (nhóm "một phần" có trung vị giống "không khớp" ở mọi thước đo). n = 25 (8 khớp). CI95% bootstrap 2.000 lần, seed 42; mẫu rất nhỏ.

| Thước đo | n | AUC | CI95% |
|---|---|---|---|
| R cũ | 25 | 0.73 | [0.50; 0.94] |
| R_excess cũ | 25 | 0.72 | [0.42; 0.98] |
| p cũ (thấp = khớp) | 25 | 0.72 | [0.41; 0.98] |
| excess mới (beat) | 25 | 0.62 | [0.32; 0.89] |
| R mới (lưới chỉ từ âm thanh) | 25 | 0.64 | [0.37; 0.89] |
| excess mới (onset mạnh) | 25 | 0.55 | [0.25; 0.84] |
| excess kết hợp | 25 | 0.60 | [0.30; 0.89] |
| p kết hợp (thấp = khớp) | 25 | 0.63 | [0.34; 0.89] |
| **Beat This! excess (chính, tiêu chí ≥ 0,80)** | 25 | 0.62 | [0.33; 0.89] |
| Beat This! R (phụ) | 24 | 0.78 | [0.51; 1.00] |

## 4. Đối chứng dương: video "khớp beat"

Pha trung bình của cắt so với beat (`ba_phase`, phần beat, âm = cắt trước beat): trung vị +0.024; R mới trung vị 0.44; excess mới trung vị +0.09. Nếu R mới cao nhưng excess thấp, LAG_S cần hiệu chỉnh về pha này (một giá trị cho mọi video).
