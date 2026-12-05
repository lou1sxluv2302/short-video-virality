# Đối chứng dương cho H1-acc (KHÁM PHÁ, ngoài kế hoạch khoá)

**Phân tích này khám phá, nằm ngoài kế hoạch khoá `reports/analysis_plan_tiktok_self.md`, và được quyết định sau khi đã xem kết quả H1** (Long duyệt 2026-12-05; thiết kế cố định trước khi chạy, không chỉnh theo kết quả). Không thay kết luận H1-acc ở `reports/t3_h1.md`. Tương quan, không nhân quả.

Sinh tự động bởi `$env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\Scripts\python.exe -m src.model.t3_positive_control --plan-locked` từ `data/results_tiktok_self/t3_positive_control.csv`.

## 1. Câu hỏi và thiết kế

Đường ống H1-acc như bản chính (nhãn R-acc fit trong fold, biến kiểm soát log(followers), log(thời lượng), log(tuổi bài), cùng nhóm đặc trưng và PCA(16) embedding fit trong fold, LightGBM tham số cố định, `fold_s42`, bootstrap theo tài khoản 2.000 lần seed 42) có phát hiện được một tín hiệu nội dung **trong tài khoản** có độ lớn biết trước không?

- Điểm tín hiệu s (seed tổ hợp c ∈ {42, 43, 44}): trọng số w ~ N(0, 1) trên 46 đặc trưng nội dung không phải embedding của 6 nhóm (sau khi bỏ đặc trưng gần hằng; NaN thay bằng trung vị; chuẩn hoá từng đặc trưng trên mọi video); s = X·w, trừ trung bình tài khoản, chuẩn hoá SD 1.
- Nhãn tiêm: d' = d + β × SD(d) × s (SD(d) = 1,507), β ∈ {0,0; 0,1; 0,2; 0,3; 0,5}; nhãn top 20% trong fold như bản chính; không đổi gì khác.
- AUC "oracle" = AUC của chính s so với nhãn OOF: lượng tín hiệu đã tiêm, theo đơn vị AUC.

**Kiểm tra β = 0:** nhãn OOF trùng `labels.parquet`; ΔAUC và CI trùng bản chính (ΔAUC gộp +0,0098 [-0,0284; +0,0491]).

## 2. Kết quả

| Seed c | β | AUC oracle | ΔAUC gộp [CI95%] | ΔAUC TB theo TK [CI95%] | (3) | (4) |
|---|---|---|---|---|---|---|
| 42 | 0,0 | 0,529 | +0,0098 [-0,0284; +0,0491] | +0,0075 [-0,0329; +0,0446] | không | không |
| 43 | 0,0 | 0,501 | +0,0098 [-0,0284; +0,0491] | +0,0075 [-0,0329; +0,0446] | không | không |
| 44 | 0,0 | 0,541 | +0,0098 [-0,0284; +0,0491] | +0,0075 [-0,0329; +0,0446] | không | không |
| 42 | 0,1 | 0,569 | +0,0434 [+0,0058; +0,0819] | +0,0515 [+0,0116; +0,0926] | đạt | đạt |
| 43 | 0,1 | 0,537 | -0,0031 [-0,0423; +0,0369] | +0,0034 [-0,0414; +0,0454] | không | không |
| 44 | 0,1 | 0,571 | +0,0314 [-0,0042; +0,0685] | +0,0201 [-0,0167; +0,0560] | không | không |
| 42 | 0,2 | 0,611 | +0,0720 [+0,0337; +0,1114] | +0,0829 [+0,0467; +0,1214] | đạt | đạt |
| 43 | 0,2 | 0,582 | +0,0096 [-0,0327; +0,0519] | +0,0166 [-0,0268; +0,0559] | không | không |
| 44 | 0,2 | 0,608 | +0,0524 [+0,0167; +0,0891] | +0,0437 [+0,0071; +0,0803] | đạt | đạt |
| 42 | 0,3 | 0,643 | +0,0834 [+0,0448; +0,1223] | +0,1032 [+0,0631; +0,1422] | đạt | đạt |
| 43 | 0,3 | 0,623 | +0,0271 [-0,0147; +0,0690] | +0,0437 [+0,0029; +0,0855] | không | không |
| 44 | 0,3 | 0,649 | +0,0846 [+0,0507; +0,1202] | +0,0887 [+0,0511; +0,1246] | đạt | đạt |
| 42 | 0,5 | 0,701 | +0,1208 [+0,0799; +0,1621] | +0,1432 [+0,1017; +0,1858] | đạt | đạt |
| 43 | 0,5 | 0,686 | +0,0955 [+0,0573; +0,1351] | +0,1201 [+0,0852; +0,1573] | đạt | đạt |
| 44 | 0,5 | 0,709 | +0,1285 [+0,0921; +0,1653] | +0,1361 [+0,0957; +0,1747] | đạt | đạt |

Tóm tắt theo β (trung bình 3 seed):

| β | AUC oracle TB | ΔAUC gộp TB | ΔAUC TB theo TK (TB) | (3) đạt | (4) đạt |
|---|---|---|---|---|---|
| 0,0 | 0,524 | +0,0098 | +0,0075 | 0/3 | 0/3 |
| 0,1 | 0,559 | +0,0239 | +0,0250 | 1/3 | 1/3 |
| 0,2 | 0,600 | +0,0447 | +0,0477 | 2/3 | 2/3 |
| 0,3 | 0,638 | +0,0650 | +0,0785 | 2/3 | 2/3 |
| 0,5 | 0,698 | +0,1149 | +0,1331 | 3/3 | 3/3 |

**β nhỏ nhất mà (3) và (4) cùng đạt ở cả 3 seed: 0,5** (AUC oracle TB 0,698; ΔAUC gộp đạt được TB +0,1149; ΔAUC TB theo tài khoản TB +0,1331).

## 3. Diễn giải

Ở 7 ô (β > 0) có ΔAUC gộp đạt được ≥ cận trên CI của bản chính (+0,0491), (3) và (4) cùng đạt ở 7/7 ô; ở 5 ô có ΔAUC gộp nhỏ hơn mức đó, cùng đạt ở 1/5 ô. Câu hỏi "một tín hiệu trong tài khoản cỡ cận trên CI của bản chính có bị phát hiện không" được trả lời bằng các con số này cho **đúng kiểu tín hiệu đã tiêm** (tổ hợp tuyến tính ngẫu nhiên của đặc trưng vô hướng, thuần trong tài khoản); tín hiệu thật có thể phi tuyến, nằm trong embedding, hoặc có phần giữa tài khoản, nên đây là kiểm tra độ nhạy của đường ống, không phải ước lượng lực cho mọi kiểu tín hiệu.

Mức tin cậy: **Medium** cho nhận định về khả năng phát hiện của đường ống với kiểu tín hiệu này (3 seed tổ hợp, một cách chia fold).

Thời gian chạy: 2,0 phút.
