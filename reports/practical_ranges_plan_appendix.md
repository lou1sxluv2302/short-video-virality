# Phụ lục kế hoạch vùng thực hành (`reports/practical_ranges_plan.md`)

File riêng để không đổi sha256 của kế hoạch đã khoá (khoá 1 ngày 2026-12-05). Mỗi phụ lục ghi ngày giờ.

## Phụ lục 1 - Cách đọc khi thực thi và Bước 0 (2026-12-05)

Statistician ghi lúc 2026-12-05 14:22, **quyết trước khi thấy kết quả**: chưa có phép tính nào dùng quan hệ đặc trưng - nhãn thật (kể cả chạy thử, vốn dùng nhãn hoán vị). Code: `src/model/pr_common.py`, `pr_smp.py`, `pr_self.py`, `pr_report.py`.

### 1.1. Cách đọc chỗ kế hoạch chưa rõ

**Khoá và chế độ chạy**
- R0. Khối khoá "KẾ HOẠCH VÙNG THỰC HÀNH - KHOÁ 1/2" được khai báo trong `pr_common.py` (`PR_LOCK1`, `PR_LOCK2`), gọi `plan_lock.require_plan_lock(block=...)`. Lý do: `src/labeling/plan_lock.py` nằm trong danh sách đặc tả của "KẾ HOẠCH P3 CUỐI - KHOÁ 2"; sửa file đó sẽ làm khối P3 khoá 2 báo lệch hash. `plan_lock.py` giữ nguyên.
- R1. `--plan-locked` (chạy thật) kiểm khoá 1 và khoá 2; `--dryrun` và `--step0`, `--bins` chỉ kiểm khoá 1; `--report-only` chỉ kiểm khoá 1.

**Đặc trưng, khoảng, ứng viên (mục 2, 4.2)**
- R2. Tempo tin cậy: `n_tempo_candidates == 1` hoặc `tempo_peak_ratio < 0,9`. Bài có `n_tempo_candidates == 0` không có `tempo_1` (thiếu).
- R3. Cả 6 đặc trưng A-V (gồm `av_xcorr_max`, `av_xcorr_zero`, vốn có giá trị cả khi < 3 cắt) chỉ dùng bài `has_cuts == 1`; ranh giới khoảng tính trên các bài đó.
- R4. Khoảng đóng bên phải (e_{k-1}, e_k]; phân vị theo nội suy tuyến tính mặc định của numpy; ranh giới trùng được gộp (gặp ở `face_frame_ratio`, có thể ở `video_duration` vì là số nguyên). `face_frame_ratio` dùng quy tắc NS6. Ranh giới bằng giá trị lớn nhất của SMP dev bị bỏ vì để lại khoảng trên cùng rỗng (gặp ở `face_frame_ratio` và `speech_ratio`: phân vị 80% của phần khác 0 bằng 1,0, tức là giá trị lớn nhất); khi đó khoảng "cao" là khoảng cuối còn lại.
- R5. Danh sách biến có khoảng "= 0" là danh sách ghi trong kế hoạch (trên SMP dev không đặc trưng nào khác có ≥ 10% bằng 0; `caption_chars` 1,7%). `has_text` chỉ là biến nhị phân.
- R6. Với K khoảng khác 0: "thấp" = khoảng 1, "cao" = khoảng K, "giữa" = khoảng 2 tới K-1 (chỉ khi K ≥ 3).
- R7. Ứng viên không kiểm được (một phía rỗng hoặc tách hoàn toàn) nhận p = 1 trong BH; m giữ cố định.

**Phép kiểm và tiêu chí của A**
- R8. Logistic `y ~ in_vùng` giải dạng đóng (mô hình bão hoà), hiệp phương sai cụm theo user với hiệu chỉnh của statsmodels G/(G-1)·(n-1)/(n-K), p chuẩn hai phía. Đã kiểm trùng statsmodels `Logit(cov_type="cluster")`.
- R9. CI hiển thị của chênh lệch: bootstrap theo user 2.000 lần, cùng các lần rút như `bootstrap.user_bootstrap` (seed 42); lần rút có một phía rỗng bị bỏ.
- R10. ALE: thang log-odds (raw score); lưới = các phân vị 0, 5, ..., 100% (khác nhau) của bài có giá trị trên SMP dev; mỗi mô hình fold tính trên bài test của fold đó có giá trị; đường ALE chưa căn giữa lấy trung bình đều 5 fold. "Trung bình ALE trong vùng trừ trung bình ALE trên toàn dải" = trung bình ALE (nội suy tuyến tính theo giá trị) của bài trong vùng trừ trung bình của mọi bài đem so của ứng viên đó. `video_duration` và độ nhạy không thời lượng dùng mô hình bản không thời lượng.
- R11. Tiêu chí 4: chênh trên bài test từng fold; fold có một phía rỗng tính là không cùng chiều.
- R12. Mô hình 4.1 = biến kiểm soát + 28 đặc trưng (`video_duration` chỉ ở bản không thời lượng) + `tempo_peak_ratio`; giá trị thiếu để nguyên cho LightGBM; bài tempo không tin cậy vẫn đưa `tempo_1` gốc vào mô hình (theo P5).
- R13. Tỷ phần hành động được: AUC_base, AUC_all là dự đoán `baseline`, `all` của `h1_oof.parquet` chấm trên nhãn đang dùng (trùng nhãn H1 khi chạy thật); CI bằng `user_bootstrap`, bỏ lần rút một lớp.
- R14. Độ nhạy thời lượng: thay nhãn không thời lượng cho các ứng viên của 4 đặc trưng gắn thời lượng ngay trong họ của chúng (`cut_rate`, `shot_len_median` ở họ chính; `words_per_min`, `speech_ratio` ở họ phụ), tính lại BH toàn họ, báo vùng đổi kết luận.
- R15. Theo dạng video: MDE = 2,8·√(p(1-p)(1/n_trong + 1/n_ngoài)), không hiệu ứng cụm (SMP ~1 bài/user), chỉ mô tả.

**Tương tác (4.3)**
- R16. Tam phân vị của từng đặc trưng tính trên bài có giá trị ở SMP dev (tempo tin cậy; A-V ≥ 3 cắt); "thấp" x ≤ t1, "cao" x > t2. Δ bản không thời lượng chỉ mô tả. CI của ô trong bảng 3 × 3 chỉ tính cho bảng tổng thể, ô ≥ 30 bài.
- R17. ALE 2 chiều: lưới thập phân vị, sai phân bậc hai gộp 5 fold, cộng dồn hai chiều; báo biên độ (max - min), không tách hiệu ứng chính, chỉ mô tả.
- R18. SHAP interaction: mô hình bản có thời lượng của từng fold, bài test; độ lớn cặp = 2·TB|φ_AB|; tỷ số với TB|φ_AA| + TB|φ_BB|.

**Null và đối chứng dương A (mục 7)**
- R19. Hoán vị theo khối: trong mỗi fold, user được nhóm theo số bài của họ trong fold; vector nhãn giữ thứ tự theo `pid`; cùng một hoán vị cho nhãn có và không thời lượng. FWER đếm vùng A họ chính hoặc tương tác A; báo thêm bản bỏ tiêu chí ALE và họ phụ (mô tả).
- R20. Đối chứng dương: 5 đặc trưng rút từ 22 đặc trưng chính (seed 42); số cặp đổi s = round(0,05 / (1/n_trong + 1/n_ngoài)) giữa bài âm trong khoảng "cao" và bài dương ngoài khoảng, trong tập bài đem so của ứng viên "cao"; nền là nhãn OOF thật; phát hiện = ứng viên "cao" đủ 4 tiêu chí (và bản bỏ ALE) với BH trên toàn họ chính.

**Kiểm phụ**
- R21. (a) tập giữ lại: ranh giới SMP dev, cụm theo user, ô tối thiểu N7; tương tác: mỗi ô góc ≥ 30 bài và ≥ 5 user; nhãn `label_dev` theo bản nhãn của ứng viên.
- R22. (b) bộ tự thu giữa kênh: CI là Wald 95% của hệ số logistic (cụm theo tài khoản); tương tác dùng 4 ô góc theo tam phân vị SMP.

**Pipeline B**
- R23. Tài khoản mang thông tin: B1 = có cả video trong và ngoài vùng trong tập đem so; B2 = x biến thiên trong các video có giá trị; B3 = cả hai đặc trưng biến thiên. < 20 tài khoản → "không kiểm được" (p = 1 trong BH).
- R24. B1 đạt: CI bootstrap theo tài khoản (2.000, seed 42, cùng các lần rút như `user_bootstrap`; bản sao tài khoản được coi là tài khoản mới, tính bằng tổng theo tài khoản) không chứa 0 theo chiều của vùng A. Chênh tỷ lệ trong kênh có trọng số là số video của tài khoản mang thông tin. ConditionalLogit chỉ dùng tài khoản có cả hai lớp nhãn.
- R25. B2: SD trong kênh gộp = √(Σ x̃² / (N - G)) trên video của tài khoản mang thông tin; p Wald cụm theo tài khoản, hiệu chỉnh G/(G-1), phân phối chuẩn; tam phân vị trong kênh tính trên video của tài khoản mang thông tin. "Lệch B2" thêm điều kiện chênh tam phân vị cùng dấu với hệ số (một hướng dẫn phải có một chiều). `tempo_1` chỉ tempo tin cậy, A-V chỉ ≥ 3 cắt.
- R26. B3: A_c, B_c chuẩn hoá trong kênh, tích được khử trung bình kênh (hiệu ứng cố định); Δ từ tỷ lệ gộp các ô góc theo tam phân vị trong kênh; "tương tác B" thêm điều kiện Δ cùng dấu với hệ số.
- R27. Null B: một hoán vị chung trong tài khoản cho `z_acc`, `label_acc`, `z_acc_nodur`, `label_acc_nodur`; B1 chỉ tính cho vùng A. Quy tắc dừng của B tính trên hai họ có BH (B2, B3): tỷ lệ lần hoán vị có ≥ 1 lệch B2 hoặc tương tác B. B1 là một phép kiểm không hiệu chỉnh bội cho mỗi vùng A (kế hoạch không ghi hiệu chỉnh), nên tỷ lệ gộp tăng cơ học theo số vùng A (≈ 1 - 0,975^k); vì vậy B1 có tỷ lệ đạt dưới null riêng cho từng vùng, vùng nào > 10% thì B1 của vùng đó chỉ là mô tả. Tỷ lệ gộp cả B1 vẫn được báo. Ghi thêm tỷ lệ p < 0,05 dưới null của phép kiểm B2 theo từng đặc trưng (hiệu chuẩn). Cách đọc này chọn sau khi chạy thử bằng nhãn hoán vị (tỷ lệ gộp 11,5% với 3 vùng thử code), trước khi có kết quả thật.
- R28. Độ nhạy B: (1) `within_account_top` thay `label_acc` ở các phần dùng nhãn (chênh, Δ, ConditionalLogit); kiểm định trên z không đổi; (2) bỏ pilot dùng nguyên `labels.parquet`, không fit lại nhãn; (3) `z_acc_nodur` cho 4 đặc trưng gắn thời lượng ở B1, B2 và các cặp B3 có chứa chúng.

**Bước 0 (5.5)**
- R29. Đầu ra giả = hoán vị trong từng tài khoản các cặp (z_acc, label_acc) thật (`video_duration`: bản không thời lượng). Cài hiệu ứng bằng đổi chỗ cặp (z, nhãn) giữa video âm trong vùng và video dương ngoài vùng trong từng tài khoản mang thông tin, s_a = Δ / (1/n_trong,a + 1/n_ngoài,a), làm tròn ngẫu nhiên, giới hạn bởi số video có sẵn; chiều dương. B1: lực = tỷ lệ lần cận dưới CI bootstrap > 0. B2: đổi chỗ giữa video âm ở tam phân vị trên và video dương ở tam phân vị dưới (tài khoản ≥ 6 video), lực = tỷ lệ p < 0,05 và hệ số > 0. Lưới 2, 3, ..., 20 điểm %; trong một lần mô phỏng mọi mức dùng chung một hoán vị. MDE tính theo mức danh nghĩa của lưới (bảo thủ hơn); báo thêm hiệu ứng thực cài được, thường thấp hơn danh nghĩa vì nhiều tài khoản nhỏ không có đủ video âm trong vùng hoặc video dương ngoài vùng để đổi.

**Chạy thử, nhãn đầu ra, báo cáo**
- R30. Chạy thử: SMP hoán vị `popularity` giữa các bài dev (seed 42) trước khi fit nhãn; `label_dev` của tập giữ lại hoán vị; bộ tự thu hoán vị nhãn trong tài khoản, `label_smp` hoán vị toàn bộ. Kiểm nhãn OOF với `h1_oof.parquet` khi chạy thử làm bằng fit lại chỉ nhãn với `popularity` thật (không đụng đặc trưng); khi chạy thật so trực tiếp nhãn của `run_variant`. Nếu không có vùng A, kiểm phụ (a), (b) và B1 chạy trên 3 ứng viên p nhỏ nhất (và 2 cặp) để thử code.
- R31. Quy tắc dừng: FWER > 10% → phần đó chỉ là mô tả. Nhãn D4 "B1 đủ lực" dùng MDE B1 của Bước 0.
- R32. Báo cáo sinh bởi `src/model/pr_report.py` (chạy qua `--report-only`); chạy thử ghi vào `data/results/dryrun_pr/practical_ranges_dryrun.md`.

### 1.2. Bước 0 - MDE trong kênh với đầu ra giả

<!-- step0:begin -->
Sinh tự động bởi `-m src.model.pr_self --step0` lúc **2026-12-05 14:25:05** (chạy 0,7 phút), trước mọi phép tính dùng quan hệ đặc trưng - nhãn thật. Đầu ra giả: (z_acc, label_acc) hoán vị trong từng tài khoản, cài hiệu ứng 2-20 điểm % bằng cách đổi chỗ cặp (z, nhãn) trong tài khoản (tỷ lệ dương chung giữ nguyên), 200 lần mỗi mức, seed 42. MDE = mức nhỏ nhất có lực ≥ 80% ở α 0,05 chưa hiệu chỉnh. Lực rất thấp = MDE > 10 điểm % hoặc không kiểm được (< 20 tài khoản mang thông tin).

- **m họ BH chính = 69**, **m họ phụ = 17** (`face_frame_ratio` có 4 khoảng khác 0 sau khi gộp ranh giới trùng).
- sha256: kế hoạch `fb554dc44b27…`, `pr_bins.json` `346de704a91d…`, `labels.parquet` `8a1ec1b79736…`.

**B1 - họ chính:** 69 ứng viên; kiểm được 69; MDE ≤ 5 điểm %: 0; 6-10: 28; > 10 hoặc > 20: 41; không kiểm được: 0.

**B1 - họ phụ:** 17 ứng viên; kiểm được 16; MDE ≤ 5 điểm %: 0; 6-10: 5; > 10 hoặc > 20: 11; không kiểm được: 1.

| Đặc trưng | Ứng viên | Họ | Video có giá trị | Video ở TK mang thông tin | TK mang thông tin | MDE B1 | Hiệu ứng thực cài ở MDE | Lực rất thấp |
|---|---|---|---|---|---|---|---|---|
| `cut_rate` | bằng 0 | main | 2.812 | 2.250 | 92 | 10 điểm % | 8,7 điểm % |  |
| `cut_rate` | thấp (Q1) | main | 2.000 | 1.507 | 85 | 15 điểm % | 12,4 điểm % | có |
| `cut_rate` | cao (Q5) | main | 2.000 | 1.383 | 75 | 13 điểm % | 10,9 điểm % | có |
| `cut_rate` | giữa (Q2-Q4) | main | 2.000 | 1.885 | 104 | 12 điểm % | 8,4 điểm % | có |
| `shot_len_median` | thấp (Q1) | main | 2.812 | 2.225 | 90 | 11 điểm % | 9,9 điểm % | có |
| `shot_len_median` | cao (Q5) | main | 2.812 | 2.297 | 94 | 10 điểm % | 9,1 điểm % |  |
| `shot_len_median` | giữa (Q2-Q4) | main | 2.812 | 2.672 | 110 | 9 điểm % | 7,2 điểm % |  |
| `motion_within_shot` | thấp (Q1) | main | 2.812 | 2.269 | 92 | 11 điểm % | 9,8 điểm % | có |
| `motion_within_shot` | cao (Q5) | main | 2.812 | 2.318 | 94 | 10 điểm % | 9,2 điểm % |  |
| `motion_within_shot` | giữa (Q2-Q4) | main | 2.812 | 2.717 | 111 | 9 điểm % | 6,6 điểm % |  |
| `brightness_mean` | thấp (Q1) | main | 2.812 | 2.300 | 95 | 10 điểm % | 9,0 điểm % |  |
| `brightness_mean` | cao (Q5) | main | 2.812 | 2.330 | 96 | 11 điểm % | 9,8 điểm % | có |
| `brightness_mean` | giữa (Q2-Q4) | main | 2.812 | 2.680 | 111 | 8 điểm % | 6,4 điểm % |  |
| `brightness_std` | thấp (Q1) | main | 2.812 | 2.203 | 88 | 9 điểm % | 8,5 điểm % |  |
| `brightness_std` | cao (Q5) | main | 2.812 | 2.454 | 100 | 10 điểm % | 8,8 điểm % |  |
| `brightness_std` | giữa (Q2-Q4) | main | 2.812 | 2.701 | 111 | 8 điểm % | 6,9 điểm % |  |
| `contrast_mean` | thấp (Q1) | main | 2.812 | 2.240 | 91 | 11 điểm % | 10,0 điểm % | có |
| `contrast_mean` | cao (Q5) | main | 2.812 | 2.446 | 101 | 10 điểm % | 9,1 điểm % |  |
| `contrast_mean` | giữa (Q2-Q4) | main | 2.812 | 2.722 | 113 | 9 điểm % | 7,0 điểm % |  |
| `saturation_mean` | thấp (Q1) | main | 2.812 | 2.346 | 95 | 10 điểm % | 9,4 điểm % |  |
| `saturation_mean` | cao (Q5) | main | 2.812 | 2.390 | 97 | 10 điểm % | 9,0 điểm % |  |
| `saturation_mean` | giữa (Q2-Q4) | main | 2.812 | 2.755 | 113 | 9 điểm % | 7,4 điểm % |  |
| `face_frame_ratio` | bằng 0 | main | 2.812 | 1.551 | 65 | 13 điểm % | 10,8 điểm % | có |
| `face_frame_ratio` | thấp (Q1) | main | 2.226 | 1.558 | 82 | 14 điểm % | 12,0 điểm % | có |
| `face_frame_ratio` | cao (Q5) | main | 2.226 | 1.979 | 90 | 9 điểm % | 7,7 điểm % |  |
| `face_frame_ratio` | giữa (Q2-Q4) | main | 2.226 | 2.179 | 106 | 8 điểm % | 6,9 điểm % |  |
| `face_area_ratio` | bằng 0 | main | 2.812 | 1.551 | 65 | 13 điểm % | 10,8 điểm % | có |
| `face_area_ratio` | thấp (Q1) | main | 2.226 | 1.687 | 83 | 13 điểm % | 11,3 điểm % | có |
| `face_area_ratio` | cao (Q5) | main | 2.226 | 1.312 | 58 | 14 điểm % | 11,7 điểm % | có |
| `face_area_ratio` | giữa (Q2-Q4) | main | 2.226 | 2.092 | 101 | 11 điểm % | 7,4 điểm % | có |
| `rms_db_mean` | thấp (Q1) | main | 2.812 | 2.447 | 100 | 10 điểm % | 8,6 điểm % |  |
| `rms_db_mean` | cao (Q5) | main | 2.812 | 1.270 | 53 | 16 điểm % | 14,3 điểm % | có |
| `rms_db_mean` | giữa (Q2-Q4) | main | 2.812 | 2.677 | 110 | 10 điểm % | 7,5 điểm % |  |
| `rms_db_std` | thấp (Q1) | main | 2.812 | 2.489 | 102 | 9 điểm % | 8,3 điểm % |  |
| `rms_db_std` | cao (Q5) | main | 2.812 | 2.459 | 99 | 12 điểm % | 10,5 điểm % | có |
| `rms_db_std` | giữa (Q2-Q4) | main | 2.812 | 2.811 | 116 | 8 điểm % | 6,1 điểm % |  |
| `onset_rate` | thấp (Q1) | main | 2.812 | 2.325 | 95 | 11 điểm % | 9,9 điểm % | có |
| `onset_rate` | cao (Q5) | main | 2.812 | 2.451 | 97 | 10 điểm % | 9,0 điểm % |  |
| `onset_rate` | giữa (Q2-Q4) | main | 2.812 | 2.775 | 113 | 8 điểm % | 6,5 điểm % |  |
| `percussive_ratio` | thấp (Q1) | main | 2.812 | 2.420 | 99 | 9 điểm % | 8,6 điểm % |  |
| `percussive_ratio` | cao (Q5) | main | 2.812 | 2.197 | 89 | 11 điểm % | 9,5 điểm % | có |
| `percussive_ratio` | giữa (Q2-Q4) | main | 2.812 | 2.772 | 114 | 8 điểm % | 6,6 điểm % |  |
| `tempo_1` | thấp (Q1) | main | 1.762 | 1.667 | 108 | 13 điểm % | 10,9 điểm % | có |
| `tempo_1` | cao (Q5) | main | 1.762 | 1.639 | 104 | 12 điểm % | 10,3 điểm % | có |
| `tempo_1` | giữa (Q2-Q4) | main | 1.762 | 1.729 | 113 | 11 điểm % | 7,7 điểm % | có |
| `tempo_strength` | thấp (Q1) | main | 2.809 | 2.046 | 83 | 11 điểm % | 9,3 điểm % | có |
| `tempo_strength` | cao (Q5) | main | 2.809 | 2.341 | 96 | 9 điểm % | 8,5 điểm % |  |
| `tempo_strength` | giữa (Q2-Q4) | main | 2.809 | 2.778 | 115 | 8 điểm % | 6,6 điểm % |  |
| `beat_cut_R` | thấp (Q1) | main | 1.711 | 1.524 | 87 | 13 điểm % | 11,0 điểm % | có |
| `beat_cut_R` | cao (Q5) | main | 1.711 | 1.454 | 86 | 15 điểm % | 13,2 điểm % | có |
| `beat_cut_R` | giữa (Q2-Q4) | main | 1.711 | 1.690 | 102 | 12 điểm % | 9,3 điểm % | có |
| `beat_cut_lag_ms` | thấp (Q1) | main | 1.711 | 1.540 | 86 | 13 điểm % | 11,4 điểm % | có |
| `beat_cut_lag_ms` | cao (Q5) | main | 1.711 | 1.589 | 92 | 13 điểm % | 11,7 điểm % | có |
| `beat_cut_lag_ms` | giữa (Q2-Q4) | main | 1.711 | 1.657 | 99 | 11 điểm % | 8,0 điểm % | có |
| `cuts_per_beat` | thấp (Q1) | main | 1.711 | 1.143 | 64 | 16 điểm % | 13,9 điểm % | có |
| `cuts_per_beat` | cao (Q5) | main | 1.711 | 1.145 | 67 | 14 điểm % | 12,0 điểm % | có |
| `cuts_per_beat` | giữa (Q2-Q4) | main | 1.711 | 1.626 | 96 | 12 điểm % | 8,3 điểm % | có |
| `onset_strength_at_cut` | thấp (Q1) | main | 1.712 | 1.527 | 89 | 13 điểm % | 11,5 điểm % | có |
| `onset_strength_at_cut` | cao (Q5) | main | 1.712 | 1.433 | 86 | 12 điểm % | 10,2 điểm % | có |
| `onset_strength_at_cut` | giữa (Q2-Q4) | main | 1.712 | 1.669 | 102 | 11 điểm % | 7,7 điểm % | có |
| `av_xcorr_max` | thấp (Q1) | main | 1.712 | 1.532 | 89 | 13 điểm % | 11,4 điểm % | có |
| `av_xcorr_max` | cao (Q5) | main | 1.712 | 1.331 | 81 | 14 điểm % | 12,1 điểm % | có |
| `av_xcorr_max` | giữa (Q2-Q4) | main | 1.712 | 1.693 | 103 | 11 điểm % | 7,9 điểm % | có |
| `av_xcorr_zero` | thấp (Q1) | main | 1.712 | 1.549 | 91 | 13 điểm % | 11,8 điểm % | có |
| `av_xcorr_zero` | cao (Q5) | main | 1.712 | 1.509 | 88 | 12 điểm % | 11,1 điểm % | có |
| `av_xcorr_zero` | giữa (Q2-Q4) | main | 1.712 | 1.666 | 100 | 11 điểm % | 8,5 điểm % | có |
| `video_duration` | thấp (Q1) | main | 2.812 | 1.945 | 78 | 11 điểm % | 9,8 điểm % | có |
| `video_duration` | cao (Q5) | main | 2.812 | 2.057 | 81 | 12 điểm % | 9,9 điểm % | có |
| `video_duration` | giữa (Q2-Q4) | main | 2.812 | 2.597 | 105 | 10 điểm % | 7,2 điểm % |  |
| `speech_ratio` | bằng 0 | secondary | 2.812 | 2.547 | 104 | 8 điểm % | 7,3 điểm % |  |
| `speech_ratio` | thấp (Q1) | secondary | 2.005 | 1.697 | 98 | 12 điểm % | 10,4 điểm % | có |
| `speech_ratio` | cao (Q5) | secondary | 2.005 | 1.764 | 94 | 12 điểm % | 10,1 điểm % | có |
| `speech_ratio` | giữa (Q2-Q4) | secondary | 2.005 | 1.927 | 109 | 10 điểm % | 8,1 điểm % |  |
| `words_per_min` | thấp (Q1) | secondary | 2.005 | 1.762 | 102 | 13 điểm % | 11,1 điểm % | có |
| `words_per_min` | cao (Q5) | secondary | 2.005 | 1.548 | 82 | 14 điểm % | 11,8 điểm % | có |
| `words_per_min` | giữa (Q2-Q4) | secondary | 2.005 | 1.914 | 109 | 11 điểm % | 8,4 điểm % | có |
| `has_text` | có | secondary | 2.812 | 2.062 | 87 | 12 điểm % | 8,1 điểm % | có |
| `text_area_ratio` | bằng 0 | secondary | 2.812 | 2.062 | 87 | 10 điểm % | 8,4 điểm % |  |
| `text_area_ratio` | thấp (Q1) | secondary | 2.074 | 1.718 | 93 | 11 điểm % | 8,9 điểm % | có |
| `text_area_ratio` | cao (Q5) | secondary | 2.074 | 1.236 | 57 | 17 điểm % | 14,0 điểm % | có |
| `text_area_ratio` | giữa (Q2-Q4) | secondary | 2.074 | 1.992 | 106 | 11 điểm % | 7,9 điểm % | có |
| `caption_chars` | thấp (Q1) | secondary | 2.812 | 2.366 | 97 | 10 điểm % | 8,2 điểm % |  |
| `caption_chars` | cao (Q5) | secondary | 2.812 | 1.473 | 61 | 13 điểm % | 11,1 điểm % | có |
| `caption_chars` | giữa (Q2-Q4) | secondary | 2.812 | 2.577 | 106 | 10 điểm % | 7,9 điểm % |  |
| `caption_generic_tags` | bằng 0 | secondary | 2.812 | 1.691 | 66 | 13 điểm % | 8,5 điểm % | có |
| `caption_generic_tags` | ≥ 3 | secondary | 2.812 | 357 | 14 | không kiểm được | - | có |

**B2 - từng đặc trưng** (hiệu ứng = chênh tỷ lệ `label_acc` giữa tam phân vị trên và dưới trong kênh):

| Đặc trưng | Video ở TK mang thông tin | TK mang thông tin | TK có tam phân vị (≥ 6 video) | MDE B2 | Hiệu ứng thực cài ở MDE | Lực rất thấp |
|---|---|---|---|---|---|---|
| `cut_rate` | 2.781 | 115 | 115 | 14 điểm % | 11,5 điểm % | có |
| `shot_len_median` | 2.811 | 116 | 116 | 15 điểm % | 12,5 điểm % | có |
| `motion_within_shot` | 2.811 | 116 | 116 | 12 điểm % | 9,9 điểm % | có |
| `brightness_mean` | 2.811 | 116 | 116 | 12 điểm % | 9,9 điểm % | có |
| `brightness_std` | 2.811 | 116 | 116 | 12 điểm % | 9,9 điểm % | có |
| `contrast_mean` | 2.811 | 116 | 116 | 11 điểm % | 9,0 điểm % | có |
| `saturation_mean` | 2.811 | 116 | 116 | 11 điểm % | 9,0 điểm % | có |
| `face_frame_ratio` | 2.727 | 112 | 112 | 13 điểm % | 10,7 điểm % | có |
| `face_area_ratio` | 2.742 | 113 | 113 | 15 điểm % | 12,2 điểm % | có |
| `rms_db_mean` | 2.811 | 116 | 116 | 12 điểm % | 9,8 điểm % | có |
| `rms_db_std` | 2.811 | 116 | 116 | 14 điểm % | 11,6 điểm % | có |
| `onset_rate` | 2.811 | 116 | 116 | 11 điểm % | 9,1 điểm % | có |
| `percussive_ratio` | 2.811 | 116 | 116 | 11 điểm % | 9,1 điểm % | có |
| `tempo_1` | 1.761 | 116 | 113 | 16 điểm % | 11,1 điểm % | có |
| `tempo_strength` | 2.808 | 116 | 116 | 11 điểm % | 9,1 điểm % | có |
| `beat_cut_R` | 1.703 | 105 | 94 | 16 điểm % | 12,0 điểm % | có |
| `beat_cut_lag_ms` | 1.703 | 105 | 94 | 15 điểm % | 11,3 điểm % | có |
| `cuts_per_beat` | 1.703 | 105 | 94 | 18 điểm % | 13,5 điểm % | có |
| `onset_strength_at_cut` | 1.704 | 105 | 94 | 17 điểm % | 12,9 điểm % | có |
| `av_xcorr_max` | 1.704 | 105 | 94 | 18 điểm % | 13,6 điểm % | có |
| `av_xcorr_zero` | 1.704 | 105 | 94 | 17 điểm % | 12,9 điểm % | có |
| `video_duration` | 2.811 | 116 | 116 | 13 điểm % | 10,7 điểm % | có |
| `speech_ratio` | 2.811 | 116 | 116 | 12 điểm % | 9,9 điểm % | có |
| `words_per_min` | 2.002 | 114 | 108 | > 20 điểm % | - | có |
| `has_text` | 2.062 | 87 | 87 | 16 điểm % | 13,1 điểm % | có |
| `text_area_ratio` | 2.781 | 115 | 115 | 14 điểm % | 11,5 điểm % | có |
| `caption_chars` | 2.811 | 116 | 116 | 16 điểm % | 13,2 điểm % | có |
| `caption_generic_tags` | 1.781 | 71 | 71 | 20 điểm % | 17,1 điểm % | có |

<!-- step0:end -->

## Phụ lục 2 - Sửa câu chữ báo cáo sau kết quả, hậu kiểm `beat_cut_R` và cách ghi README (2026-12-05)

Report-writer ghi ngày 2026-12-05, **sau khi có kết quả thật** và sau phản biện của critic. Không đổi phép tính đã khoá, không chạy lại `--plan-locked` (lượt thật), không đọc popularity của tập giữ lại. Mọi số trong báo cáo vẫn sinh từ file kết quả.

### 2.1. Thay đổi code trình bày và hash

- `src/model/pr_report.py` (thuộc khối "KẾ HOẠCH VÙNG THỰC HÀNH - KHOÁ 2") chỉ sửa phần câu chữ và cách trình bày; không đổi `output_labels` (nhãn đầu ra theo D4) và không có phép tính mới trên dữ liệu.
  - Bản khoá 2 sao lưu ở `logs/pr_report_2026-12-05_lock2.py.bak`, sha256 `89a493d48a7bc8852306556148f4f0a178214f8d0ed9b63fdb142bf5cb6b52fe` (trùng hash ở khối khoá 2).
  - Bản mới: sha256 `9f7017e18857ddc1e8ce9073241cf23915ec2f9873d368a7603d6f419d1a64e1`.
  - Hệ quả: khối khoá 2 của `pr_report.py` không còn khớp, nên lượt thật (`--plan-locked` không kèm `--report-only`) sẽ dừng. Đúng ý: lượt thật không được chạy lại.
- Báo cáo sinh lại bằng `-m src.model.pr_smp --plan-locked --report-only` (chỉ kiểm khoá 1, phụ lục 1 R1), không bị từ chối. So với bản trước (`logs/practical_ranges_2026-12-05_v1.md.bak`): chỉ thêm câu, cột và bảng hậu kiểm. Không ô số nào của bản cũ đổi giá trị.
- Đầu vào mới chỉ để trình bày, không dùng khi chạy thử (`--dryrun`):
  - `data/results_tiktok_self/pr_null_b2_calibration.csv` (đã sinh ở lượt thật);
  - `data/results/dryrun_pr/pr_poscontrol.csv` (đối chứng dương trên nền null của chạy thử);
  - `data/results/p3_holdout_h1.csv` (AUC tập giữ lại, thay số "0,69" từng gõ tay trong mục Hạn chế);
  - `data/results/pr_posthoc_*.csv` và `pr_posthoc_meta.json` (mục 2.3).
- File phụ lục này cũng nằm trong khối khoá 2. Thêm phụ lục 2 làm đổi hash của nó (bản trước: `64e03a5de4fb96b682485454b75c264862837497647582847c3b265396b91290`, sao lưu `logs/practical_ranges_plan_appendix_2026-12-05_lock2.md.bak`). Một file không ghi được hash của chính nó, nên hash mới ghi ở `PLAN.md` mục 7.

### 2.2. Các sửa câu chữ (theo critic)

1. **`beat_cut_R`:** ghi rõ `beat_cut_R` thô phụ thuộc số lần cắt (docstring `src/extract/av_sync_features.py`). Vùng "R thấp" chủ yếu là video nhiều cắt, không chứng minh cắt lệch nhạc tốt hơn; không mâu thuẫn và không thay kết luận H2. Thêm hậu kiểm mục 2.3.
2. **Bản đồ giữa kênh:** thêm câu "8 vùng A ứng với 4 tín hiệu: tối/tương phản thấp, bão hoà cao, không có mặt người, `beat_cut_R` thô thấp".
3. **Đối chứng dương A:** thay câu tỷ lệ gộp bằng mô tả theo đặc trưng: số đặc trưng phát hiện đủ 4 tiêu chí và khi bỏ tiêu chí ALE; các lần lặp gần như giống nhau; ALE giữ cố định nên tiêu chí ALE không phản ứng với hiệu ứng cài; chênh tổng lúc phát hiện được; tỷ lệ phát hiện trên nền null của chạy thử. Kết luận: lực ở mức D1 thấp.
4. **Hướng dẫn trong kênh:** đoạn về `video_duration` (lệch B2, mong manh, hai độ nhạy không giữ, lực thấp, hai cách giải thích khác). Thêm chiều ngược ở SMP giữa các kênh (chưa đạt) và câu cho 27 đặc trưng còn lại.
5. **Cột kiểm phụ (a), (b):** ghi chênh kèm chiều.
   - (a) chỉ mô tả cùng/ngược chiều (kế hoạch 4.4), kèm p.
   - (b): đạt / cùng chiều chưa đạt / ngược chiều.
   - Ghi chú: bão hoà "không lặp lại ở tập giữ lại"; `face_frame_ratio` = 0 ngược chiều ở bộ tự thu.
6. **Cột "Cùng chiều theo form" (k/5, từ `pr_form_regions.csv`, mô tả)** và câu: "Không do khác biệt giữa 5 nhóm hình thức (cùng chiều trong hầu hết nhóm), nhưng vẫn có thể là dấu vết của thể loại, tài khoản hoặc thị trường; SMP không tách được." Thêm khả năng mặt = 0 trùng với video tối do bộ dò mặt (chưa kiểm).
7. **Mô hình hành động được:** "'hành động được' nghĩa là đo được và có thể chỉnh, không có nghĩa là chỉnh thì kết quả đổi".
8. **Tương tác:** không cặp nào đạt. Nêu cận loại trừ được từ CI chưa hiệu chỉnh bội (lấy từ `abs_upper`) và những gì không loại trừ được; trong kênh không nêu cận. Một gợi ý khám phá yếu (cặp có |Δ| lớn nhất, không lặp lại trong kênh, dùng R thô).
9. **Null B:** "B1 không có hiệu chỉnh bội; không nhãn đầu ra nào phụ thuộc B1". Thêm dòng hiệu chuẩn Wald B2: đánh dấu đặc trưng có tỷ lệ p < 0,05 dưới null > 10% (`words_per_min`).
10. **Hạn chế:**
    - số phép kiểm trong 5 họ BH riêng;
    - nhiều kênh của bộ tự thu được tìm qua hashtag transition/montage nên quần thể kênh khác SMP;
    - sai số của bộ dò cắt và thước đo khớp beat (`reports/p1_cut_validation.md`, `reports/p3_beat_validation.md`);
    - ranh giới khoảng là dẫn xuất SMP, không công bố;
    - AUC tập giữ lại đọc từ file.

### 2.3. Hậu kiểm mô tả `beat_cut_R_excess` (KHÔNG ghi trước)

- **Lý do:** critic chỉ ra vùng "R thô thấp" có thể là hiệu ứng số lần cắt. Quyết định thêm sau khi đã thấy kết quả thật, nên chỉ là mô tả: không kiểm định, không ngưỡng, không đổi nhãn đầu ra.
- **Script:** `src/explain/pr_posthoc.py` (sha256 `b4938975d949839a7d1d644810cd631cd41d3d33d842c67d933193c4764cfe19`).
- **Đầu vào:**
  - đặc trưng từ `data/features/model_table.parquet` (chỉ hàng dev);
  - nhãn `data/results/h1_oof.parquet`, bản `with_duration` (OOF dev; hash ghi vào `pr_posthoc_meta.json`, trùng khoá 1).
  - Không đọc tập giữ lại.
- **Phép tính:**
  - chỉ bài có ≥ 3 cắt (`has_cuts == 1`);
  - tỷ lệ nhãn dương theo 5 phân vị của `beat_cut_R_excess`, của `n_cuts` (phân vị trùng được gộp) và của R thô (để đối chiếu, kèm trung vị số cắt);
  - CI bootstrap theo user, 2.000 lần, seed 42.
- **Kết quả:** `data/results/pr_posthoc_*.csv`; bảng và cách đọc ở `reports/practical_ranges.md` (mục "Bản đồ giữa các kênh").
- **Đọc (Low):**
  - theo `beat_cut_R_excess`, tỷ lệ phẳng;
  - chênh nằm ở phân vị nhiều cắt nhất;
  - phân vị R thô thấp nhất là video nhiều cắt.
  - Câu 3 của README vì vậy ghi rõ "tín hiệu đi theo số lần cắt" thay vì chỉ "phụ thuộc số lần cắt".

### 2.4. Cách ghi README

- **`video_duration` ghi Low**, thận trọng hơn quy tắc mục 6 (Low-Medium cho "lệch B2"). Lý do:
  - hai độ nhạy hỏng (within_account_top, bỏ tài khoản pilot);
  - q sát ngưỡng;
  - lực thấp (MDE B2 lớn hơn chênh quan sát);
  - ở SMP giữa các kênh chiều ngược lại.
- **8 vùng A:** mục 8 kế hoạch cho README chỉ đưa mục có nhãn "Hướng dẫn trong kênh" hoặc "Đặc điểm kênh".
  - README chỉ đưa một mục nhãn "Hướng dẫn" (`video_duration`), không có ngưỡng số.
  - Các vùng A (nhãn "Chưa đủ lực trong kênh") được nhắc bằng lời như "bản đồ giữa kênh, mô tả, chưa đủ lực trong kênh", không ngưỡng số, không trình bày như hướng dẫn.
  - Đây là mở rộng câu chữ để README không giấu kết quả khám phá và kết quả âm, không đổi nhãn đầu ra.
- **Không đưa ngưỡng số nào vào README:** ranh giới là dẫn xuất SMP.
  - Các số tròn trong README lấy từ `reports/practical_ranges.md`:
    - "khoảng 5-9 điểm %" = chênh của các vùng A tối/tương phản/không mặt và các vùng họ phụ không chữ/không lời;
    - "khoảng 10-20 điểm %" = cận `abs_upper` của 8 cặp.

## Phụ lục 3 - Bỏ ranh giới số SMP khỏi báo cáo trước khi công khai (2026-12-05)

Ghi sau kết quả, theo phát hiện chặn C1 của security-auditor: `reports/practical_ranges.md` in ranh giới phân vị chính xác tính từ đặc trưng SMP (nội dung của `pr_bins.json`, dẫn xuất SMP), trái với kế hoạch mục 8 và phụ lục này ("không công bố").

- `src/model/pr_report.py`: bỏ cột "Khoảng (SMP)" ở ba bảng vùng, bỏ cột "Khoảng" ở bảng hậu kiểm theo phân vị, bỏ số cắt ở ranh giới phân vị cao nhất của `n_cuts`, sửa một câu hạn chế. Không đổi phép tính, không đổi `output_labels`.
  - Bản trước: sha256 `9f7017e18857ddc1e8ce9073241cf23915ec2f9873d368a7603d6f419d1a64e1`, sao lưu `logs/pr_report_2026-12-05_pre_publish.py.bak`.
  - Bản mới: sha256 ghi ở `PLAN.md` mục 7.
- Báo cáo sinh lại bằng `-m src.model.pr_smp --plan-locked --report-only` (khoá 1 đạt, 14 file). So với `logs/practical_ranges_2026-12-05_v2.md.bak`: chỉ mất các ô ranh giới và câu hạn chế đổi; không ô số nào khác đổi giá trị.
- Bản phụ lục trước phụ lục 3: sha256 `08e80b289b369ef680ae171ed27472448c000d8e2aec20d976d9d7d56a5530b0`, sao lưu `logs/practical_ranges_plan_appendix_2026-12-05_pre_publish.md.bak`.
