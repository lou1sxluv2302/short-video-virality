# Bộ TikTok tự thu - mô tả nhãn R-acc, R-smp và điều kiện sửa nhãn (kế hoạch mục 5)

Sinh tự động bởi `SVV_DATASET=tiktok_self python -m src.labeling.t2_labels --plan-locked` (kiểm sha256 của kế hoạch, `acc_label.py`, `folds.parquet` theo `PLAN.md` mục 7 trước khi chạy). Script chỉ đọc lượt xem, biến kiểm soát và cờ độ nhạy; **không đọc đặc trưng nội dung, nhãn Haiku hay bảng mô hình**. Mọi nhãn là out-of-fold trên `fold_s42` (labeler và ngưỡng fit trên 4 fold train, chấm fold còn lại). Không gọi tên tài khoản (quyết định A1). Kết quả: `data/labels_tiktok_self/labels.parquet`, `t2_summary.json`.

Ký hiệu: TL = thời lượng; R-acc = vượt mức thường của chính tài khoản (nhãn chính); R-smp = vượt kỳ vọng theo followers như SMP, với log10(lượt xem). Tương quan, không nhân quả.

## 1. Mẫu và tài khoản

- Mẫu phân tích: 2.812 video / 117 tài khoản; có nhãn: 2.812 video / 117 tài khoản.
- Tài khoản bị loại vì < 12 bài tham chiếu (`MIN_REF`): **0**.
- Bài tham chiếu của các tài khoản có nhãn: 32.620.
- Số bài tham chiếu mỗi tài khoản: min 12, P25 64, trung vị 163, P75 343, max 1.985; 15 tài khoản có ≤ 30 bài khác (m dùng mọi bài khác).
- Khoảng ngày của 30 bài lân cận dùng cho m_i (theo video): trung vị 76,1 ngày, max 543,1 ngày. Theo tài khoản (trung vị của tài khoản): min 4,6, trung vị 80,0, max 543,1 ngày.
- s_a chạm sàn 0,10: 1 tài khoản.
- Số tài khoản có cả hai lớp (ngưỡng 20%): R-acc 112; R-acc không TL 111; R-smp 93; R-smp không TL 93.

## 2. Phân phối d, z_acc, z_smp

d = (log10 lượt xem - m_i) / s_a (không phụ thuộc fold). z là phần dư chuẩn hoá out-of-fold.

| Thống kê | d | z_acc | z_acc không TL | z_smp | z_smp không TL |
|---|---|---|---|---|---|
| n | 2.812 | 2.812 | 2.812 | 2.812 | 2.812 |
| Trung bình | 0,317 | -0,001 | 0,000 | -0,031 | -0,031 |
| SD | 1,507 | 1,011 | 1,010 | 1,369 | 1,352 |
| Skewness | 2,176 | 2,235 | 2,239 | 0,330 | 0,339 |
| Min | -3,913 | -2,914 | -2,884 | -4,718 | -4,612 |
| P1 | -2,009 | -1,487 | -1,503 | -3,049 | -2,903 |
| P5 | -1,319 | -1,093 | -1,085 | -2,132 | -2,079 |
| P25 | -0,612 | -0,626 | -0,624 | -0,991 | -0,966 |
| P50 | 0,000 | -0,211 | -0,209 | -0,088 | -0,095 |
| P75 | 0,831 | 0,347 | 0,346 | 0,790 | 0,799 |
| P95 | 3,053 | 1,851 | 1,862 | 2,378 | 2,329 |
| P99 | 6,162 | 3,951 | 3,956 | 3,539 | 3,495 |
| Max | 14,127 | 9,504 | 9,503 | 5,001 | 4,836 |

Tỷ lệ nhãn dương chung (ngưỡng 20%): R-acc 20,1% (564/2.812); R-acc không TL 20,2% (567/2.812); R-smp 20,8% (586/2.812); R-smp không TL 21,1% (594/2.812).

## 3. Tỷ lệ nhãn dương theo nhóm (ngưỡng 20%)

Nếu nhãn không còn gắn với nhóm, mỗi dòng gần 20%. Chỉ mô tả, không kiểm định.

**Theo tài khoản** (phân phối tỷ lệ dương của từng tài khoản)

| Nhãn | Min | P10 | P25 | Trung vị | P75 | P90 | Max | TK 0 dương | TK toàn dương |
|---|---|---|---|---|---|---|---|---|---|
| R-acc | 0,0% | 7,1% | 13,3% | 20,0% | 26,7% | 33,3% | 100,0% | 4 | 1 |
| R-acc không TL | 0,0% | 7,0% | 13,3% | 20,0% | 26,7% | 33,0% | 100,0% | 5 | 1 |
| R-smp | 0,0% | 0,0% | 3,6% | 13,8% | 31,2% | 56,7% | 100,0% | 21 | 3 |
| R-smp không TL | 0,0% | 0,0% | 3,6% | 15,4% | 32,1% | 59,9% | 100,0% | 22 | 2 |

**Tầng followers**

| Tầng followers | Video | Tài khoản | R-acc | R-acc không TL | R-smp | R-smp không TL |
|---|---|---|---|---|---|---|
| <1k | 15 | 1 | 26,7% | 26,7% | 13,3% | 20,0% |
| 1k-10k | 336 | 17 | 22,6% | 22,3% | 16,4% | 15,8% |
| 10k-100k | 748 | 33 | 22,3% | 22,3% | 21,3% | 21,7% |
| 100k-1m | 1.155 | 44 | 18,4% | 18,8% | 21,6% | 22,3% |
| 1m+ | 558 | 22 | 18,6% | 18,6% | 21,5% | 21,3% |

**Thị trường**

| Thị trường | Video | Tài khoản | R-acc | R-acc không TL | R-smp | R-smp không TL |
|---|---|---|---|---|---|---|
| en | 1.196 | 47 | 20,6% | 20,7% | 17,6% | 17,6% |
| unk | 825 | 36 | 20,4% | 20,7% | 22,5% | 22,2% |
| vn | 791 | 34 | 19,0% | 18,8% | 24,0% | 25,3% |

**Tầng thời gian**

| Tầng thời gian | Video | Tài khoản | R-acc | R-acc không TL | R-smp | R-smp không TL |
|---|---|---|---|---|---|---|
| s0 | 1.494 | 113 | 20,5% | 20,5% | 19,8% | 19,8% |
| s1 | 1.318 | 109 | 19,6% | 19,8% | 22,0% | 22,6% |

**Tuổi bài (ngũ phân vị)**

| Tuổi bài (ngũ phân vị) | Video | Tài khoản | R-acc | R-acc không TL | R-smp | R-smp không TL |
|---|---|---|---|---|---|---|
| 33-81 ngày | 563 | 102 | 20,1% | 20,2% | 21,0% | 21,3% |
| 81-139 ngày | 562 | 102 | 19,0% | 19,2% | 23,3% | 23,5% |
| 139-243 ngày | 562 | 105 | 21,5% | 21,4% | 21,5% | 21,7% |
| 243-400 ngày | 562 | 108 | 20,3% | 20,5% | 22,1% | 22,4% |
| 400-582 ngày | 563 | 94 | 19,4% | 19,5% | 16,3% | 16,7% |

**Đường vào**

| Đường vào | Video | Tài khoản | R-acc | R-acc không TL | R-smp | R-smp không TL |
|---|---|---|---|---|---|---|
| a_users | 391 | 17 | 15,1% | 15,1% | 22,0% | 22,8% |
| hashtag_edit | 1.328 | 55 | 20,3% | 20,4% | 17,6% | 17,7% |
| known | 208 | 9 | 19,7% | 19,7% | 19,2% | 19,2% |
| niche_format | 592 | 24 | 21,1% | 21,3% | 23,3% | 23,6% |
| pilot | 293 | 12 | 23,5% | 23,9% | 30,0% | 30,7% |

**Ngũ phân vị s_a (theo tài khoản)**

| Ngũ phân vị s_a (theo tài khoản) | Video | Tài khoản | R-acc | R-acc không TL | R-smp | R-smp không TL |
|---|---|---|---|---|---|---|
| Q1 (s_a 0,100-0,290) | 600 | 24 | 20,0% | 20,3% | 9,3% | 9,2% |
| Q2 (s_a 0,293-0,391) | 559 | 23 | 18,8% | 18,8% | 28,1% | 29,2% |
| Q3 (s_a 0,393-0,450) | 570 | 23 | 23,0% | 23,0% | 16,8% | 16,1% |
| Q4 (s_a 0,450-0,558) | 538 | 23 | 20,4% | 20,4% | 20,6% | 21,2% |
| Q5 (s_a 0,560-1,378) | 545 | 24 | 18,0% | 18,2% | 30,5% | 31,2% |

## 4. Trùng khớp R-acc và R-smp (Jaccard)

| Ngưỡng top | R-acc vs R-smp | R-acc vs R-smp (không TL) | R-acc có/không TL | R-smp có/không TL |
|---|---|---|---|---|
| 10% | 0,340 | 0,327 | 0,962 | 0,861 |
| 20% | 0,402 | 0,402 | 0,970 | 0,897 |
| 30% | 0,431 | 0,439 | 0,965 | 0,918 |

## 5. Độ nhạy với ngưỡng 10/20/30%

Số nhãn dương và tỷ lệ (out-of-fold, ngưỡng fit trên fold train).

| Ngưỡng top | R-acc | R-acc không TL | R-smp | R-smp không TL |
|---|---|---|---|---|
| 10% | 282 (10,0%) | 283 (10,1%) | 297 (10,6%) | 306 (10,9%) |
| 20% | 564 (20,1%) | 567 (20,2%) | 586 (20,8%) | 594 (21,1%) |
| 30% | 848 (30,2%) | 848 (30,2%) | 858 (30,5%) | 851 (30,3%) |

## 6. Làm tròn lượt xem cắt qua ngưỡng

Video có khoảng làm tròn [v - u/2; v + u) của chính nó cắt qua ngưỡng nhãn (u: 0 dưới 10.000, 100 đến 1.000.000, 100.000 từ 1.000.000; giữ nguyên m_i, s_a và labeler của fold). Ảnh hưởng của làm tròn lên m_i của video khác không tính ở đây (độ nhạy 12 lo phần đó).

| Nhãn (20%) | Video cắt qua ngưỡng | Tỷ lệ trên mẫu |
|---|---|---|
| R-acc | 9 | 0,32% |
| R-acc không TL | 3 | 0,11% |
| R-smp | 4 | 0,14% |
| R-smp không TL | 4 | 0,14% |

## 7. Điều kiện sửa nhãn T1/T2 (kế hoạch mục 5.2, nhãn R-acc OOF bản chính)

| Điều kiện | Giá trị quan sát | Ngưỡng kích hoạt | Kích hoạt? |
|---|---|---|---|
| T1: 12 tài khoản nhiều nhãn dương nhất chiếm | 19,3% | > 40% | không |
| T2: tỷ lệ dương theo ngũ phân vị s_a | Q1 20,0%; Q2 18,8%; Q3 23,0%; Q4 20,4%; Q5 18,0% | ngoài 10%-30% | không |

**Kết luận: T1 và T2 đều không kích hoạt.** Giữ định nghĩa R-acc như kế hoạch; chuyển sang H1.
