# So sánh mô tả với SMP (kế hoạch mục 7)

Sinh tự động bởi `$env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\Scripts\python.exe -m src.model.t3_compare --plan-locked` từ `data/results_tiktok_self/t3_compare_*.parquet` (kế hoạch khoá; sha256 kiểm trước khi chạy). **Chỉ mô tả** (mục 4.2), nhãn R-smp cùng đặc tả với SMP. Chỉ so **hướng và độ lớn chuẩn hoá** (ΔAUC; độ dốc H2 theo SD), không so AUC tuyệt đối, không gộp hai bộ. Không diễn giải là "đã thay đổi theo thời gian": không tách được thời gian khỏi khác biệt lấy mẫu và thước đo (SMP: `popularity` chưa rõ định nghĩa, ~1 bài/user; bộ mới: log lượt xem, 117 tài khoản chọn tay, followers hiện tại). R-acc không có bản SMP nên không xuất hiện ở đây. Tương quan, không nhân quả. Các chỗ kế hoạch chưa rõ và cách hiểu khi chạy (ghi chú thực thi) được tổng hợp ở `reports/analysis_plan_tiktok_self_appendix.md`.

## 1. Tập hài hoà

- Thời lượng ≤ 90 s ở cả hai bộ.
- log10(followers + 1): SMP (dev, 2.968 user) P5 2,332, P95 6,531; bộ mới (117 tài khoản) P5 3,356, P95 6,495 → khoảng chung [3,356; 6,495] (≈ 2.270 đến 3.128.510 followers).

- Toàn bộ: SMP 3.400 bài / 2.968 user; bộ mới 2.812 video / 117 tài khoản.
- Hài hoà: SMP 2.392 bài / 2.121 user; bộ mới 2.461 video / 104 tài khoản.

Nhãn và ngưỡng fit lại trong fold của tập hài hoà (SMP: cột `fold` của tập phát triển; bộ mới: `fold_s42`). Tập giữ lại của SMP không được đọc.

## 2. H1: ΔAUC (all - baseline)

| Tập | Bản | Bộ mới [CI95%] | SMP [CI95%] | Hướng | Khác biệt (mới - SMP) [CI95%] | CI khác biệt không chứa 0 |
|---|---|---|---|---|---|---|
| Toàn bộ | có thời lượng | +0,0396 [-0,0109; +0,0926] | +0,1557 [+0,1227; +0,1881] | cùng | -0,1161 [-0,1772; -0,0546] | có |
| Toàn bộ | không thời lượng | +0,0667 [-0,0064; +0,1358] | +0,1282 [+0,0951; +0,1615] | cùng | -0,0615 [-0,1421; +0,0153] | không |
| Hài hoà | có thời lượng | +0,0789 [+0,0167; +0,1383] | +0,1512 [+0,1128; +0,1889] | cùng | -0,0723 [-0,1426; -0,0013] | có |
| Hài hoà | không thời lượng | +0,0741 [+0,0036; +0,1414] | +0,1274 [+0,0902; +0,1650] | cùng | -0,0533 [-0,1337; +0,0278] | không |

**Không đủ điều kiện gọi là "không nhất quán với SMP"**: khác biệt có CI không chứa 0 ở một số ô nhưng không đủ cả ba điều kiện (toàn bộ và hài hoà, có và không thời lượng).

- Kết quả H1-smp của bộ mới trên tập hài hoà là **mô tả, không thay kết luận H1-smp** (`reports/t3_h1.md` mục 2). Bỏ 13 tài khoản (117 → 104) làm ΔAUC (có thời lượng) đổi từ +0,0396 thành +0,0789 (× 2,0): đây là dấu hiệu bất ổn do mẫu nhỏ, không phải thêm bằng chứng.
- Cấu trúc khác nhau: SMP có ~1,15 bài/user nên ΔAUC của SMP về cơ bản là khác biệt **giữa** user; ΔAUC gộp R-smp của bộ mới trộn phần giữa tài khoản (+0,090) và phần trong tài khoản (-0,026) (`reports/t3_h1.md` mục 2), nên một phần khoảng cách với SMP có thể do khác cấu trúc dữ liệu.

"Hướng" so dấu của ước lượng điểm; khi CI của một bộ chứa 0 thì hướng của bộ đó chưa xác định, nên "ngược" ở dòng đó không phải bằng chứng về hướng trái nhau.

## 3. H2: độ dốc `beat_cut_R` tại M = 1, theo SD (độ dốc × SD R / SD z)

| Tập | Bản | Bộ mới [CI95%] | SMP [CI95%] | Hướng | Khác biệt (mới - SMP) [CI95%] | CI khác biệt không chứa 0 |
|---|---|---|---|---|---|---|
| Toàn bộ | có thời lượng | -0,027 [-0,121; +0,075] | +0,030 [-0,045; +0,110] | **ngược** | -0,058 [-0,179; +0,065] | không |
| Toàn bộ | không thời lượng | -0,001 [-0,087; +0,086] | +0,024 [-0,044; +0,095] | **ngược** | -0,025 [-0,135; +0,087] | không |
| Hài hoà | có thời lượng | -0,017 [-0,107; +0,079] | +0,008 [-0,090; +0,106] | **ngược** | -0,024 [-0,159; +0,110] | không |
| Hài hoà | không thời lượng | -0,019 [-0,101; +0,066] | +0,007 [-0,079; +0,092] | **ngược** | -0,026 [-0,144; +0,096] | không |

**Không thấy khác biệt có CI không chứa 0** ở ô nào; không gọi là "không nhất quán với SMP".

"Hướng" so dấu của ước lượng điểm; khi CI của một bộ chứa 0 thì hướng của bộ đó chưa xác định, nên "ngược" ở dòng đó không phải bằng chứng về hướng trái nhau.

## 4. Mức tin cậy và ghi chú thực thi

- Mức tin cậy: **Low** (khác đại lượng nhãn, khác cách chọn mẫu, số đơn vị độc lập của bộ mới nhỏ).
- CI của khác biệt: lần rút bootstrap i của bộ mới trừ lần rút i của SMP (hai bộ bootstrap độc lập, mỗi bộ 2.000 lần, seed 42; cắt về số lần rút hợp lệ ít hơn nếu có lần rút bị bỏ vì một lớp).
- Kế hoạch ghi "so lại" trên tập hài hoà mà không nói rõ cách nhãn: hiểu là chạy lại toàn bộ phân tích (nhãn, ngưỡng, PCA, mô hình) trên tập con, như các độ nhạy theo tập con (mục 6).
- Kế hoạch không nói H2 có cần tập hài hoà không: chạy cả H1 và H2 trên tập hài hoà. Bản không thời lượng của H2 dùng `z_nodur ~ beat_cut_R * M + cut_rate * M` (như `p3_h2.md`). Độ dốc chuẩn hoá = độ dốc × SD(R) / SD(z) của chính mẫu đó.
- Phân vị followers tính trên một giá trị mỗi user/tài khoản (SMP: tập phát triển, không đọc tập giữ lại).
- Số liệu SMP toàn bộ được tính lại từ `data/results/h1_oof.parquet` và `h2_beat.load_sample` và đối chiếu khớp với `data/results/h1_summary.csv`, `h2_main.csv`.

- Thời gian chạy: 3,2 phút.
