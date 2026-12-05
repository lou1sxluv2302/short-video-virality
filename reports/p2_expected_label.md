# Bước 2 - Nhãn vượt kỳ vọng và chia dữ liệu

Sinh tự động bởi `python -m src.labeling.expected_label`. Mọi số liệu nhãn chỉ tính trên **tập phát triển**, out-of-fold (fit trên 4 fold, chấm fold còn lại); `popularity` của tập giữ lại không được đọc.

## 1. Chia dữ liệu

Mốc thời gian: phân vị 85% của `post_time` = 2023-07-21 17:55:36.

| Phần | Số bài | Số user | Ghi chú |
|---|---|---|---|
| dev | 3,400 | 2,968 | bài trước mốc; 5 fold GroupKFold theo user, seed 42 |
| holdout | 539 | 520 | bài sau mốc của user chưa từng đăng trước mốc; khoá tới cuối P3 |
| excluded | 61 | 58 | bài sau mốc của user đã có bài trước mốc (loại để không trùng user, giữ thứ tự thời gian) |

- dev: 2022-01-01 đến 2023-07-21
- excluded: 2023-07-21 đến 2023-08-31
- holdout: 2023-07-21 đến 2023-08-31

Kích thước fold: fold 0: 693 bài / 594 user; fold 1: 682 bài / 594 user; fold 2: 655 bài / 594 user; fold 3: 692 bài / 593 user; fold 4: 678 bài / 593 user.

## 2. Định nghĩa (quyết định D4, 2026-12-03)

- Kỳ vọng: `popularity` (giữ nguyên thang) ~ B-spline bậc 3 của log10(followers+1) (nút ở min/trung vị/max của fold train, ngoại suy tuyến tính) + ngày đăng + log(thời lượng).
- Độ phân tán: |phần dư| ~ cùng spline → phần dư chuẩn hoá z = phần dư / độ phân tán. **z là biến liên tục cho H2.**
- Vượt kỳ vọng = z ≥ phân vị 80% của z trên fold train.
- Lý do: `popularity` có trần (~13,35), đường kỳ vọng cong và phân tán hẹp lại ở tài khoản lớn; bản tuyến tính (định nghĩa 2026-12-01) để nhãn còn phụ thuộc followers (mục 4).

## 3a. Hồi quy theo fold - có thời lượng (bản chính)

R² test = 1 - SS(phần dư thô)/SS quanh trung bình fold test. Hệ số spline không in.

| Fold | n train | n test | R² train | R² test | Ngưỡng z | Tỷ lệ dương (test) | post_day | log_duration |
|---|---|---|---|---|---|---|---|---|
| 0 | 2,707 | 693 | 0.367 | 0.321 | 1.149 | 17.6% | 0.0019 | -0.1195 |
| 1 | 2,718 | 682 | 0.344 | 0.400 | 1.129 | 19.4% | 0.0019 | -0.1309 |
| 2 | 2,745 | 655 | 0.359 | 0.352 | 1.130 | 23.4% | 0.0019 | -0.1687 |
| 3 | 2,708 | 692 | 0.352 | 0.383 | 1.125 | 18.2% | 0.0017 | -0.1435 |
| 4 | 2,722 | 678 | 0.371 | 0.300 | 1.142 | 21.7% | 0.0017 | -0.1477 |

## 3b. Hồi quy theo fold - không thời lượng

R² test = 1 - SS(phần dư thô)/SS quanh trung bình fold test. Hệ số spline không in.

| Fold | n train | n test | R² train | R² test | Ngưỡng z | Tỷ lệ dương (test) | post_day |
|---|---|---|---|---|---|---|---|
| 0 | 2,707 | 693 | 0.365 | 0.317 | 1.153 | 17.9% | 0.0019 |
| 1 | 2,718 | 682 | 0.342 | 0.397 | 1.133 | 19.1% | 0.0018 |
| 2 | 2,745 | 655 | 0.356 | 0.353 | 1.128 | 23.8% | 0.0019 |
| 3 | 2,708 | 692 | 0.350 | 0.381 | 1.121 | 18.5% | 0.0016 |
| 4 | 2,722 | 678 | 0.369 | 0.299 | 1.146 | 21.2% | 0.0016 |

## 4. Nhãn còn phụ thuộc biến kiểm soát không?

Nếu đã khử hết, tỷ lệ dương ở mỗi nhóm gần 20%. So bản chính với bản tuyến tính (2026-12-01).

**log10(followers+1), thập phân vị**

| Khoảng | n | Tỷ lệ dương - chính | Tỷ lệ dương - tuyến tính |
|---|---|---|---|
| (-0.001, 2.885] | 340 | 20.9% | 15.0% |
| (2.885, 3.545] | 340 | 20.9% | 23.2% |
| (3.545, 4.096] | 340 | 21.8% | 28.2% |
| (4.096, 4.497] | 340 | 23.5% | 30.6% |
| (4.497, 4.835] | 340 | 15.6% | 19.4% |
| (4.835, 5.172] | 340 | 17.1% | 21.8% |
| (5.172, 5.482] | 342 | 19.6% | 22.2% |
| (5.482, 5.876] | 338 | 19.5% | 18.3% |
| (5.876, 6.322] | 350 | 21.7% | 16.0% |
| (6.322, 8.197] | 330 | 19.4% | 5.5% |

**log(thời lượng), ngũ phân vị**

| Khoảng | n | Tỷ lệ dương - chính | Tỷ lệ dương - tuyến tính |
|---|---|---|---|
| (0.692, 2.303] | 717 | 20.5% | 22.9% |
| (2.303, 2.773] | 675 | 20.6% | 20.9% |
| (2.773, 3.367] | 664 | 19.1% | 20.3% |
| (3.367, 3.989] | 667 | 18.1% | 16.5% |
| (3.989, 6.397] | 677 | 21.6% | 19.5% |

**Quý đăng**

| Khoảng | n | Tỷ lệ dương - chính | Tỷ lệ dương - tuyến tính |
|---|---|---|---|
| 2022Q1 | 168 | 23.8% | 22.6% |
| 2022Q2 | 179 | 20.7% | 17.9% |
| 2022Q3 | 395 | 19.2% | 19.2% |
| 2022Q4 | 493 | 23.1% | 24.5% |
| 2023Q1 | 833 | 20.4% | 20.5% |
| 2023Q2 | 1,041 | 17.8% | 17.7% |
| 2023Q3 | 291 | 19.9% | 20.6% |

User có 0 follower: 1 bài.

Tương quan Spearman của z với: log followers +0.020, ngày đăng +0.005, log thời lượng -0.000, popularity gốc +0.815.

## 5. Phân phối z (out-of-fold, bản chính)

| Thống kê | Giá trị |
|---|---|
| Trung bình | -0.001 |
| Độ lệch chuẩn | 1.221 |
| Skewness | -0.313 |
| Kurtosis (dư) | 0.007 |
| Phân vị 1% | -2.878 |
| Phân vị 5% | -2.018 |
| Phân vị 25% | -0.894 |
| Phân vị 50% | 0.069 |
| Phân vị 75% | 0.932 |
| Phân vị 80% | 1.139 |
| Phân vị 95% | 1.827 |
| Phân vị 99% | 2.200 |
| Tỷ lệ nhãn dương | 20.0% (680/3,400) |

## 6. Độ nhạy và độ ổn định

| Ngưỡng top | Số dương (có TL) | Số dương (không TL) | Jaccard có/không TL | Jaccard với bản tuyến tính | Jaccard với top `popularity` gốc |
|---|---|---|---|---|---|
| 10% | 337 | 335 | 0.89 | 0.61 | 0.42 |
| 20% | 680 | 682 | 0.93 | 0.76 | 0.53 |
| 30% | 1,019 | 1,030 | 0.94 | 0.85 | 0.58 |

Nhãn out-of-fold so với nhãn fit trên toàn bộ dev (ngưỡng 20%): Jaccard 0.97, khớp 99.4% số bài. Số này cao nghĩa là nhãn ít phụ thuộc vào fold dùng để fit.

Tương quan Spearman giữa z và phần dư tuyến tính: 0.988.

## 7. Cách dùng trong P3

- `load_split()` đọc `data/labels/split.parquet` (`pid`, `uid`, `split`, `fold`).
- Trong mỗi fold: `ExpectedLabeler(controls).fit(train_df, y_train)`, rồi `.label()` (H1, H3) / `.residual()` (z, H2) cho cả train và test. Không fit trên toàn bộ dev hay trên tập giữ lại.
- Bản không thời lượng: `ExpectedLabeler('no_duration')`. Bản đối chứng: `kind='linear'`.

## 8. Hạn chế

- Chưa rõ `popularity` đo gì (bài MVP gợi ý `log2(r/d)+1`, chưa có xác nhận) → không đổi ra lượt xem.
- Followers không rõ ghi nhận lúc nào; có thể đã tăng nhờ chính video viral → phần dư của video viral bị kéo xuống.
- Trần của `popularity` làm phân tán hẹp ở tài khoản lớn; z bù phần này bằng mô hình độ phân tán, nhưng video tài khoản lớn chạm trần thì không phân biệt được mức vượt.
