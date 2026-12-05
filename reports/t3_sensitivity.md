# Bộ TikTok tự thu - phân tích độ nhạy bắt buộc (kế hoạch mục 6)

Sinh tự động bởi `$env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\Scripts\python.exe -m src.model.t3_sensitivity --plan-locked` từ `data/results_tiktok_self/t3_sensitivity.csv` (kế hoạch khoá; sha256 kiểm trước khi chạy). Mọi dòng ở đây là **phụ** (độ nhạy của H1-acc và H2); dòng 6 và 13 **chỉ mô tả**. Kết luận chính chỉ dựa trên bản chính (`reports/t3_h1.md`, `reports/t3_h2.md`). Tương quan, không nhân quả. Các chỗ kế hoạch chưa rõ và cách hiểu khi chạy (ghi chú thực thi) được tổng hợp ở `reports/analysis_plan_tiktok_self_appendix.md`.

Cách tính: H1-acc chỉ `all` và `baseline`, `fold_s42`; CI bootstrap theo tài khoản (2.000 lần, seed 42). Theo tập con (2-9, 13): d giữ nguyên (tập tham chiếu đầy đủ), labeler và ngưỡng 20% fit lại trong từng fold trên tập con. 10a, 10b, 10d, 12: tính lại d theo biến thể; 10d bỏ video có d = NaN. 1: nhãn và baseline bỏ thời lượng (H2: `z_nodur ~ beat_cut_R * M + cut_rate * M`). 10c chỉ đổi ngưỡng nhị phân nên không chạy cho H2 và không tính vào quy tắc bền của H2.

Bản chính: H1-acc ΔAUC gộp +0,0098 [-0,0284; +0,0491]; H2 độ dốc tại M = 1 +0,075 [-0,271; +0,409].

## 1. Bảng độ nhạy

| # | Độ nhạy | Kế hoạch (video / TK) | Thực tế (video / TK) | H1-acc ΔAUC gộp [CI95%] | ΔAUC TB theo TK [CI95%] | (3) / (4) | Bền (H1) | H2 độ dốc M = 1 [CI95%] | Bền (H2) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Bỏ thời lượng (nhãn và biến kiểm soát) | 2.812 / 117 | 2.812 / 117 | +0,0003 [-0,0404; +0,0417] | -0,0031 [-0,0453; +0,0402] | không / không | **không bền** | +0,199 [-0,113; +0,497] (n 1.711) | bền |
| 2 | Chỉ tầng s1 | 1.318 / 109 | 1.318 / 109 | -0,0017 [-0,0558; +0,0528] | +0,0062 [-0,0473; +0,0605] | không / không | **không bền** | +0,120 [-0,336; +0,508] (n 813) | bền |
| 3 | Bỏ tài khoản pilot | 2.519 / 105 | 2.519 / 105 | +0,0221 [-0,0196; +0,0642] | +0,0058 [-0,0317; +0,0432] | không / không | bền | +0,079 [-0,325; +0,445] (n 1.498) | bền |
| 4 | Bỏ tài khoản quen (`known`) | 2.604 / 108 | 2.604 / 108 | +0,0088 [-0,0352; +0,0524] | +0,0129 [-0,0271; +0,0505] | không / không | bền | -0,031 [-0,401; +0,315] (n 1.610) | **không bền** |
| 5 | Bỏ tài khoản tìm qua hashtag dựng | 1.484 / 62 | 1.484 / 62 | -0,0190 [-0,0732; +0,0405] | -0,0079 [-0,0592; +0,0448] | không / không | **không bền** | -0,053 [-0,613; +0,543] (n 841) | **không bền** |
| 6 (mô tả) | Chỉ tài khoản A:users (chỉ mô tả) | 391 / 17 | 391 / 17 | +0,0645 [-0,0456; +0,1782] | +0,0109 [-0,0946; +0,1317] | không / không | - | -1,425 [-3,315; +0,189] (n 278) | - |
| 7 | Bỏ video mồi (#transition… / #montage…) | 2.758 / 117 | 2.758 / 117 | -0,0085 [-0,0478; +0,0316] | +0,0097 [-0,0273; +0,0462] | không / không | **không bền** | +0,086 [-0,298; +0,413] (n 1.684) | bền |
| 8 | Bỏ tài khoản đăng lại/tổng hợp hoặc < 1.000 followers | 2.600 / 109 | 2.600 / 109 | +0,0048 [-0,0358; +0,0495] | +0,0102 [-0,0327; +0,0548] | không / không | **không bền** | -0,059 [-0,438; +0,318] (n 1.544) | **không bền** |
| 9 | Chỉ video ≤ 90 s | 2.697 / 116 | 2.697 / 116 | +0,0102 [-0,0325; +0,0518] | -0,0002 [-0,0402; +0,0403] | không / không | bền | +0,097 [-0,253; +0,451] (n 1.600) | bền |
| 10a | R-acc với trung vị cả cửa sổ thay cho cục bộ | 2.812 / 117 | 2.812 / 117 | +0,0408 [-0,0015; +0,0854] | +0,0317 [-0,0139; +0,0816] | không / không | bền | +0,035 [-0,349; +0,419] (n 1.711) | **không bền** |
| 10b | R-acc không chia s_a | 2.812 / 117 | 2.812 / 117 | -0,0142 [-0,0543; +0,0257] | -0,0141 [-0,0570; +0,0292] | không / không | **không bền** | +0,120 [-0,252; +0,466] (n 1.711) | bền |
| 10c | Ngưỡng top 20% trong từng tài khoản (không áp dụng cho H2) | 2.811 / 116 | 2.811 / 116 | -0,0021 [-0,0380; +0,0324] | -0,0072 [-0,0479; +0,0320] | không / không | **không bền** | không áp dụng | - |
| 10d | Bài lân cận = bài tham chiếu trong ±45 ngày | 2.803 / 117 | 2.803 / 117 | +0,0276 [-0,0101; +0,0632] | +0,0281 [-0,0053; +0,0632] | không / không | bền | +0,071 [-0,284; +0,436] (n 1.704) | bền |
| 13_en (mô tả) | Thị trường en (chỉ mô tả) | 1.196 video | 1.196 / 47 | -0,0342 [-0,0882; +0,0221] | -0,0383 [-0,0991; +0,0262] | không / không | - | +0,001 [-0,462; +0,304] (n 766) | - |
| 13_vn (mô tả) | Thị trường vn (chỉ mô tả) | 791 video | 791 / 34 | +0,0557 [-0,0146; +0,1311] | +0,0630 [-0,0083; +0,1337] | không / không | - | +0,208 [-0,664; +1,030] (n 498) | - |
| 13_unk (mô tả) | Thị trường unk (chỉ mô tả) | 825 video | 825 / 36 | -0,0145 [-0,0861; +0,0694] | -0,0023 [-0,0799; +0,0805] | không / không | - | +0,047 [-0,738; +1,074] (n 447) | - |
| 12 | Làm tròn lượt xem (20 lần rút, seed 42); điểm = trung vị | 2.812 / 117 | 2.812 / 117 | +0,0052 (khoảng -0,0062 đến +0,0148) | +0,0085 (khoảng -0,0018 đến +0,0210) | giữ nguyên (3) 20/20, (4) 20/20 | bền | +0,074 (khoảng +0,072 đến +0,077); kết luận giữ nguyên 20/20 | bền |

## 2. Quy tắc bền (N-3, B4)

Không bền = ước lượng điểm đổi dấu, hoặc giảm > 50% khi ước lượng chính > 0 (ước lượng chính ≤ 0 thì chỉ xét đổi dấu). CI rộng ra do ít tài khoản không tính. Đếm trên 1-5, 7-10d, 12.

- **H1-acc:** 7/13 độ nhạy không bền (1, 2, 5, 7, 8, 10b, 10c) → hạ một bậc từ Medium. Mức tin cậy của kết luận H1-acc: **Low**. Kế hoạch chỉ ghi trước **quy tắc hạ bậc** (N-3, B4: ≥ 3 độ nhạy không bền → hạ một bậc); mức khởi điểm Medium do người phân tích đặt lúc chạy, không ghi trước. Việc hạ bậc (7/13 độ nhạy không bền) mang tính cơ học: ước lượng chính chỉ +0,0098 nên điều kiện "giảm > 50%" bị kích hoạt bởi dao động nhỏ; kết luận nhị phân (tiêu chí (3) và (4)) giữ nguyên ở 16/16 độ nhạy đơn và 20/20 lần rút làm tròn.
- **H2:** 4/12 độ nhạy không bền (không tính 10c) (4, 5, 8, 10a) → mức tin cậy của H2: **Low** (đã ở mức thấp nhất).

Làm tròn (12): 10/20 lần rút không bền theo ΔAUC gộp, 0/20 theo độ dốc H2.

Kết luận nhị phân qua các độ nhạy (đối chiếu, không thay quy tắc bền): tiêu chí (3) của H1-acc đạt ở 0/16 dòng độ nhạy đơn và 0/20 lần rút làm tròn; CI độ dốc H2 không chứa 0 ở 0/15 dòng có H2. Ước lượng chính của H1-acc gần 0 (CI chứa 0), nên điều kiện "giảm > 50%" dễ bị kích hoạt bởi dao động nhỏ; quy tắc vẫn áp dụng đúng chữ.

## 3. H1-smp (độ nhạy 1 và 12, phụ)

| Độ nhạy | ΔAUC gộp R-smp | CI95% | (3) |
|---|---|---|---|
| Bản chính (có thời lượng, nhắc lại) | +0,0396 | [-0,0109; +0,0926] | không |
| 1. Bỏ thời lượng | +0,0667 | [-0,0064; +0,1358] | không |
| 12. Làm tròn, trung vị 20 lần rút | +0,0425 | khoảng điểm +0,0349 đến +0,0480 | giữ nguyên 20/20 |

Dấu ΔAUC R-smp giữ nguyên ở 20/20 lần rút làm tròn.

## 4. Ghi chú thực thi

- Độ nhạy 12 có 20 lần rút nhưng quy tắc bền nói về "ước lượng điểm": dùng **trung vị** của 20 ước lượng điểm làm ước lượng của độ nhạy; báo cáo kèm số lần rút riêng lẻ không bền và khoảng min-max.
- Độ nhạy 12: một RNG seed 42, lần rút i dùng lần jitter thứ i của toàn bộ lượt xem trong danh sách liệt kê (`acc_label.jitter_views`), rồi tính lại m, s_a, d và log10 lượt xem (R-smp) từ cùng lần rút.
- Độ nhạy 1 cho H1-acc trùng bản không thời lượng ở `t3_h1.md` (cùng dự đoán).
- 13: thị trường là thuộc tính của video (ASR), một tài khoản có thể có video ở nhiều thị trường.
- Thời gian chạy lần cuối: 17,9 phút (chạy sạch, không dùng lại file độ nhạy nào).
