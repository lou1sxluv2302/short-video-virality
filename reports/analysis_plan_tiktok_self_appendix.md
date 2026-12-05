# Phụ lục kế hoạch phân tích bộ tự thu (sau khi khoá)

Phụ lục của `reports/analysis_plan_tiktok_self.md` (khoá 2026-12-05).

**Vì sao là file riêng.** Kế hoạch ghi "phụ lục ở cuối file", nhưng file kế hoạch đã được băm và mọi lệnh chạy đều kiểm hash (`--plan-locked`). Thêm vào cuối file sẽ đổi hash và chặn việc tái lập. Phụ lục vì vậy tách riêng; mọi thay đổi sau khoá ghi ở đây, có ngày.

## Phụ lục 1 (2026-12-05): cách đọc khi thực thi

Phụ lục này **không đổi** phân tích chính. Nó ghi lại những chỗ kế hoạch chưa nói rõ, mà người phân tích (statistician) phải chọn cách đọc khi viết code.

**Cột "Quyết lúc nào".** Ghi theo mốc thời gian sửa file code và log; không có bản lưu code giữa chừng. Các mốc:
- code lõi `t3_core.py` sửa lần cuối 09:58;
- kết quả H1 đầu tiên 10:11, kết quả H2 10:13;
- kết quả so sánh 10:33-10:35.

**Chạy lại sạch.** Lần chạy lại không dùng cache cho **55/55 file kết quả trùng từng byte** với lần chạy đầu: 52 file trùng byte, 3 file meta chỉ khác thời gian chạy. Bản lưu lần chạy đầu: `logs/results_tiktok_self_2026-12-05_run1/`.

| # | Chỗ chưa rõ trong kế hoạch | Cách đọc đã dùng | Quyết lúc nào | Ảnh hưởng kết quả |
|---|---|---|---|---|
| 1 | Lặp 5 seed chia fold cho "bản chính" (mục 4.1). Mục 4.4 lại ước thời gian cho "15 cấu hình × 2 bản × 5 seed" | Chỉ bản có thời lượng, chỉ `all` và `baseline`; thêm CI và tiêu chí cho từng seed | Trước kết quả (log lần 1) | Không đổi kết luận seed 42 |
| 2 | Độ nhạy 12 có 20 lần rút, nhưng quy tắc bền nói về một "ước lượng điểm" | Trung vị của 20 ước lượng; báo kèm số lần rút không bền và min-max | Không xác định được (code phần báo cáo sửa sau kết quả) | Không: cả trung vị (0,0052) lẫn trung bình (0,0055) đều > 50% × 0,0098 |
| 3 | "CI không chứa 0" ở tiêu chí (4) | Cận dưới > 0, vì tuyên bố là nội dung *giúp* đoán | Trước kết quả (`t3_core.py`) | Không: tiêu chí (3) đã không đạt |
| 4 | "Mâu thuẫn" giữa Δρ và ΔAUC (mục 4.3 khoản 5) | Hai CI khác nhau ở việc có loại trừ 0 hay không. Nếu đọc là "khác dấu" thì không có mâu thuẫn | Trước kết quả (`t3_core.py`) | Chỉ ảnh hưởng câu chữ: báo cáo ghi có mâu thuẫn, kết luận theo ΔAUC |
| 5 | Bảng cấu hình đầy đủ chỉ nêu cho R-acc | Chạy cả cho R-smp, gắn nhãn khám phá, không hiệu chỉnh đa kiểm định | Logic trước kết quả; câu chữ không xác định được | Không |
| 6 | Công thức H2 không thời lượng | Dùng công thức SMP: `z_nodur ~ beat_cut_R*M + cut_rate*M` (trùng `p3_h2.md`) | Trước kết quả | Không |
| 7 | Tập hài hoà "rồi so lại" (mục 7) | Fit lại nhãn, ngưỡng, PCA và mô hình trong fold của tập con; H2 cũng so trên tập hài hoà. CI khác biệt = lần rút i của bộ mới trừ lần rút i của SMP (hai bootstrap độc lập) | Trước kết quả (log lần 1 cho thấy phép refit đã chạy) | Có: H1-smp ở tập hài hoà +0,079 [+0,017; +0,138]. Đây chỉ là mô tả, không thay kết luận H1-smp |
| 8 | Nhóm text_meta | 7 đặc trưng (`caption_emojis` không gần hằng trên bộ này), đúng quy tắc mục 4.1 | Trước kết quả | Không |
| 9 | Mẫu H2 | 1.711 video thay vì 1.712: 1 video thiếu `beat_cut_R` | Trước kết quả | Không đáng kể |
| 10 | Mức tin cậy khởi điểm trước quy tắc hạ bậc (kế hoạch chỉ ghi quy tắc) | Statistician đặt H1-acc = Medium → hạ thành **Low** theo quy tắc (7/13 độ nhạy không bền) | **Khả năng cao là sau khi thấy kết quả H1** | Mức chính thức dùng **Low**, đúng theo quy tắc. Việc hạ bậc là cơ học vì ước lượng chính chỉ ~0,01; kết luận nhị phân giữ nguyên ở 16/16 độ nhạy và 20/20 lần rút |

## Phụ lục 2 (2026-12-05): đối chứng dương - phân tích KHÁM PHÁ ngoài kế hoạch

- **Đề xuất và duyệt:** critic đề xuất, Long duyệt, **sau khi đã thấy kết quả H1**.
- **Thiết kế** (chốt trước khi chạy):
  - Cài vào nhãn d một tín hiệu tuyến tính, thuần trong tài khoản, tạo từ 46 đặc trưng vô hướng.
  - 3 tổ hợp ngẫu nhiên (seed 42-44) × β ∈ {0; 0,1; 0,2; 0,3; 0,5} lần SD(d).
  - Pipeline giữ nguyên như H1-acc.
- **Kết quả và báo cáo:** `reports/t3_positive_control.md`. Không thay đổi kết luận nào của kế hoạch.
