# P3 - Kết quả tổng hợp: H1-H3 trên SMP-Video và tập giữ lại (mở một lần)

Sinh tự động bởi `$env:PYTHONUTF8=1; .venv\Scripts\python.exe -m src.explain.p3_results` (`src/explain/p3_results.py`) chỉ từ file kết quả: `h1_summary.csv`, `h2_main.csv`, `h2_sensitivity.csv`, `h3_kw.csv`, `h3_meta.json`, `p3_holdout_h1.csv`, `p3_holdout_h2.csv`, `p3_holdout_meta.json`, `dryrun/null_calibration.json` (thư mục `data/results/`) và `data/results_tiktok_self/t3_h1_metrics.csv`, `t3_compare_smp.json` (chỉ để đặt bối cảnh); vài số của kiểm tra caption đọc từ báo cáo sinh tự động `reports/p3_caption_check.md`. Script không fit mô hình và không mở file `popularity`. Trước khi viết, script kiểm tra: file kết quả tập giữ lại trùng sha256 ghi trong log mở một lần (`logs/p3_holdout_reads.jsonl`); `reports/p3_final_plan.md` trùng hash khoá 1 trong `PLAN.md` mục 7; các file khoá 2 không đổi lúc chạy; `h1_summary.csv` trùng hash khoá 2.

Báo cáo chi tiết: `reports/p3_h1.md`, `p3_h2.md`, `p3_h3.md`, `p3_holdout.md`. Kế hoạch: `reports/p3_final_plan.md` và phụ lục `reports/p3_final_plan_appendix.md`. **Mọi kết quả là tương quan, không phải nhân quả.**

## Tóm tắt

- **H1 (Medium):** trên tập giữ lại (539 bài của user không có bài nào trong mẫu SMP trước mốc), thêm đặc trưng nội dung vào biến kiểm soát làm AUC tăng +0,155 (CI95% [+0,073; +0,237]); bản không thời lượng +0,138 [+0,051; +0,225]. Lặp lại theo tiêu chí ghi trước; ước lượng dev nằm trong CI của tập giữ lại. AUC của mô hình đầy đủ trên tập giữ lại là 0,688 (AUC - 0,5 = +0,188, CI95% [+0,131; +0,245]); baseline chỉ biến kiểm soát gần mức ngẫu nhiên (0,533) vì nhãn đã được trừ đi chính các biến đó. Đây là mức phân biệt khiêm tốn, không đủ để dự đoán từng video. Vì gần như mỗi user chỉ có một bài, kết quả không tách được đặc điểm của video khỏi đặc điểm của tài khoản/người tạo: đặc trưng nội dung có thể đang nhận diện loại tài khoản thường có popularity cao so với số followers.
- **H2 (Low):** không phát hiện tương quan giữa cắt khớp beat (`beat_cut_R`) và mức vượt kỳ vọng ở video dựng theo nhạc, cả trên dev (+0,160 [-0,239; +0,586]) lẫn tập giữ lại (+0,018 [-1,211; +1,226]); thước đo khớp beat phân biệt yếu.
- **H3 (khám phá, Low):** mô hình dựa vào các nhóm đặc trưng với tỷ phần khác nhau theo dạng video, rõ nhất ở trục hình thức (6/6 nhóm có ε² ≥ 0,01; lớn nhất lời nói (ASR) ε² 0,144); trục ý định 1/6. ε² của lời nói theo hình thức có thể phần lớn là cơ học (đặc trưng lời nói gần như trống ở video không lời); ε² của âm thanh theo hình thức tụt từ 0,032 xuống 0,004 ở bản không thời lượng. Không đủ để nói về "ngữ pháp" khác nhau giữa các dạng.
- **Diễn giải (Low, giả thuyết):** trên SMP, đặc trưng nội dung giúp phân biệt bài vượt kỳ vọng so với quy mô tài khoản; trên bộ tự thu, tín hiệu **trong** tài khoản chưa phát hiện. Một cách giải thích có thể là tín hiệu SMP nằm nhiều ở khác biệt giữa tài khoản/người tạo; chưa kiểm định.
- **Hạn chế lớn nhất:** chưa rõ `popularity` đo gì (không đổi ra lượt xem); followers không rõ ghi lúc nào; một tập giữ lại nhỏ.

## 1. Câu hỏi và nhãn

- **Câu hỏi:** yếu tố nội dung nào (hình ảnh, âm thanh, đồng bộ A-V, caption/tag, lời nói, chữ trên màn hình) **tương quan** với việc một video **vượt kỳ vọng** so với quy mô tài khoản.
- **Nhãn:** `popularity` của SMP-Video được hồi quy theo spline log(followers) + ngày đăng + log(thời lượng); phần dư chia cho độ phân tán theo followers → z; top 20% z = "vượt kỳ vọng". Hồi quy và ngưỡng chỉ fit trên phần train. Luôn báo thêm bản không dùng thời lượng (`reports/p2_expected_label.md`).
- **`popularity` chưa rõ đo gì** (bài MVP gợi ý `log2(r/d)+1`, chưa có xác nhận) → báo cáo **không** gọi nhãn là "lượt xem/ngày" và không đổi ngược ra lượt xem.
- **H1:** đặc trưng nội dung thêm tín hiệu ngoài biến kiểm soát (ΔAUC). **H2:** ở video dựng theo nhạc, cắt khớp beat tương quan với mức vượt kỳ vọng. **H3:** mô hình dựa vào nhóm đặc trưng khác nhau theo dạng video (khám phá).

## 2. Dữ liệu

- SMP-Video 2025, 4.000 bài train có nhãn: dev 3.400 bài / 2.968 user (267 user có > 1 bài; trung bình 1,15 bài/user); tập giữ lại 539 bài / 520 user, không trùng user với dev, đăng sau mốc thời gian; 61 bài loại ra.
- Mô hình: LightGBM tham số cố định, seed 42; CV 5 fold theo user trên dev; PCA(16) cho embedding fit trong fold.
- Nhóm đặc trưng (số cột): hình ảnh 10; âm thanh 8; đồng bộ A-V 9; caption/tag 6 + 16 PC; lời nói (ASR) 7 + 16 PC; chữ trên màn hình (OCR) 5 + 16 PC. Bỏ gần hằng: `has_audio`, `is_silent`, `caption_emojis`; bỏ `suggested_words` vì nghi rò rỉ.

## 3. H1 - nội dung thêm tín hiệu ngoài biến kiểm soát

Tiêu chí ghi trước cho tập giữ lại (`p3_final_plan.md` mục 3.3): **"lặp lại" = CI95% không chứa 0 và ΔAUC ≥ 0,01**, kết luận theo bản có thời lượng, ngưỡng dev. CI: bootstrap cặp theo user, 2.000 lần, seed 42. So sánh dev với tập giữ lại chỉ để tham khảo (dev là AUC gộp OOF của 5 mô hình, 5 ngưỡng; tập giữ lại là 1 mô hình, 1 ngưỡng).

| Bản | Nguồn | Nhãn dương | AUC baseline | AUC all | ΔAUC | CI95% | Theo tiêu chí | Ước lượng dev nằm trong CI |
|---|---|---|---|---|---|---|---|---|
| có thời lượng | dev (OOF 5 fold, 3.400 bài) | - | 0,496 | 0,652 | +0,156 | [+0,123; +0,188] | tham chiếu (P3 dev) | - |
| có thời lượng | tập giữ lại, ngưỡng dev (**chính**) | 104/539 | 0,533 | 0,688 | +0,155 | [+0,073; +0,237] | lặp lại | có |
| có thời lượng | tập giữ lại, top 20% trong tập (độ nhạy) | 108/539 | 0,513 | 0,686 | +0,173 | [+0,093; +0,253] | lặp lại | có |
| không thời lượng | dev (OOF 5 fold, 3.400 bài) | - | 0,519 | 0,647 | +0,128 | [+0,095; +0,162] | tham chiếu (P3 dev) | - |
| không thời lượng | tập giữ lại, ngưỡng dev (**chính**) | 104/539 | 0,536 | 0,673 | +0,138 | [+0,051; +0,225] | lặp lại | có |
| không thời lượng | tập giữ lại, top 20% trong tập (độ nhạy) | 108/539 | 0,523 | 0,674 | +0,150 | [+0,066; +0,235] | lặp lại | có |

![H1 dev và tập giữ lại](figures/p3_h1_dev_vs_holdout.png)

- Mô hình chỉ nội dung (không biến kiểm soát) trên tập giữ lại: AUC 0,669, ΔAUC so với baseline +0,136 [+0,054; +0,220] (dev +0,144).
- Ước lượng điểm của AUC baseline trên 0,5 (0,533 [0,468; 0,599]), và AUC(all) - 0,5 = +0,188 [+0,131; +0,245], nên ΔAUC không bị phồng do baseline dưới mức ngẫu nhiên; không hạ bậc theo quy tắc ghi trước.
- Hiệu chuẩn null trước khi mở (500 bộ nhãn giả trên dự đoán đóng băng): ΔAUC trung bình +0,0019 (SD 0,0436); tỷ lệ "lặp lại" nhầm 3,0% (200 bộ có bootstrap). ΔAUC quan sát được bằng 3,6 lần SD của phân phối null. Phép kiểm này đo hiệu chuẩn CI, không kiểm tra rò rỉ.
- Đóng góp riêng của từng nhóm (bỏ một nhóm khỏi `all`, bản có thời lượng): trên dev có CI không chứa 0 ở hình ảnh +0,021 [+0,007; +0,035]; caption/tag +0,023 [+0,007; +0,039]; trên tập giữ lại không nhóm nào có CI không chứa 0 (tập giữ lại nhỏ, các nhóm trùng thông tin với nhau). Không đọc thứ hạng nhóm từ tập giữ lại.
- Kiểm tra caption (`reports/p3_caption_check.md`, dev): ΔAUC của caption +0,135 còn +0,063 khi đã biết hình thức/ý định (Haiku v3) → khoảng một nửa tín hiệu caption (53%) trùng với hình thức/ý định của video. Phép kiểm này không nhắm tới rò rỉ; chưa có kiểm tra riêng cho việc caption bị sửa sau khi đăng.

## 4. H2 - cắt khớp beat ở video dựng theo nhạc

Mô hình ghi trước (`PLAN.md` 1.1): `z ~ beat_cut_R × M + log(thời lượng) × M + cut_rate × M`, OLS; kết luận theo độ dốc `beat_cut_R` tại M = 1 (M = điểm "dựng theo nhạc" = (Haiku v6 + quy tắc đặc trưng) / 2). Tập giữ lại: OLS fit lại, chỉ đọc hướng và CI (lực thấp).

| Tập | Phân tích | n | Độ dốc tại M = 1 (z / 1 đơn vị R) | CI95% | 1 SD R ↔ SD z [CI95%] |
|---|---|---|---|---|---|
| dev | chính | 2.059 | +0,160 | [-0,239; +0,586] (bootstrap user) | +0,030 [-0,045; +0,110] |
| dev | không thời lượng | 2.059 | +0,129 | [-0,235; +0,494] (SE cụm) | +0,024 [-0,044; +0,095] |
| dev | M = R (độ nhạy) | 2.059 | +0,055 | [-0,302; +0,413] (SE cụm) | - |
| tập giữ lại | chính | 341 | +0,018 | [-1,211; +1,226] (bootstrap user) | +0,004 [-0,254; +0,257] |
| tập giữ lại | không thời lượng | 341 | -0,061 | [-1,163; +1,010] (bootstrap user) | - |
| tập giữ lại | M = R (độ nhạy) | 341 | +0,035 | [-0,952; +1,027] (bootstrap user) | - |

- Mọi CI chứa 0 → **không phát hiện** tương quan. Trên dev, CI theo SD loại trừ được tương quan dương lớn hơn cận trên (0,110 SD z cho 1 SD R). Cận trên này áp cho thước đo `beat_cut_R`; vì thước đo phân biệt yếu nên không loại trừ được tương quan với cắt khớp beat thật. Tập giữ lại có CI rất rộng, không thêm thông tin về độ lớn.
- Thước đo `beat_cut_R` chỉ phân biệt yếu video khớp beat với không khớp theo nhãn tay (`reports/p3_beat_validation.md`), nên tương quan thật (nếu có) có thể bị pha loãng. Không chạy H2b với thước đo mới vì không thước đo nào tốt hơn.

## 5. H3 - tỷ phần SHAP theo dạng video (khám phá, chỉ dev)

share_g = Σ|SHAP| của nhóm g / Σ|SHAP| của 6 nhóm nội dung, theo từng bài (mô hình `all`, bản có thời lượng). Kruskal-Wallis giữa các loại, 6 nhóm × 2 trục = 12 kiểm định, BH q < 0,05; ε² = H / (n - 1). Cách đọc ghi trước: ε² < 0,01 không đáng kể, 0,01-0,06 nhỏ, ≥ 0,06 trung bình trở lên. Trục lấy từ nhãn Haiku v3.

| Trục | Nhóm | n | ε² | Cách đọc | q < 0,05 |
|---|---|---|---|---|---|
| hình thức | hình ảnh | 3.400 | 0,02770 | nhỏ | có |
| hình thức | âm thanh | 3.400 | 0,03170 | nhỏ | có |
| hình thức | đồng bộ A-V | 3.400 | 0,06864 | trung bình trở lên | có |
| hình thức | caption/tag | 3.400 | 0,07542 | trung bình trở lên | có |
| hình thức | lời nói (ASR) | 3.400 | 0,14378 | trung bình trở lên | có |
| hình thức | chữ trên màn hình (OCR) | 3.400 | 0,01666 | nhỏ | có |
| ý định | hình ảnh | 3.400 | 0,04942 | nhỏ | có |
| ý định | âm thanh | 3.400 | 0,00991 | không đáng kể | có |
| ý định | đồng bộ A-V | 3.400 | 0,00996 | không đáng kể | có |
| ý định | caption/tag | 3.400 | 0,00913 | không đáng kể | có |
| ý định | lời nói (ASR) | 3.400 | 0,00865 | không đáng kể | có |
| ý định | chữ trên màn hình (OCR) | 3.400 | 0,00427 | không đáng kể | có |

- 12/12 kiểm định có q < 0,05 (n = 3.400 nên gần như mọi khác biệt đều có ý nghĩa thống kê); chỉ 7 có ε² ≥ 0,01: trục hình thức 6/6 (3 ở mức trung bình trở lên), trục ý định 1/6 (hình ảnh, mức nhỏ). Lớn nhất: lời nói (ASR) theo trục hình thức, ε² 0,14378 (lời nói chiếm tỷ phần cao nhất ở video dạng nói; `reports/p3_h3.md`).
- **Diễn giải "ngữ pháp" khác nhau giữa các dạng video: Low.** Tỷ phần SHAP chỉ cho biết mô hình **dựa vào** nhóm nào ở dạng nào; khác biệt có thể đến từ phân phối đặc trưng khác nhau giữa các dạng (ví dụ video nói có nhiều lời hơn), không nhất thiết từ cách nội dung tương quan với nhãn.
- imp_g là tổng |SHAP| nên tăng theo số cột của nhóm (caption/tag, lời nói, chữ trên màn hình có thêm 16 PC embedding) → không đọc mức share giữa các nhóm như thứ hạng; so sánh giữa các loại trong cùng nhóm không bị ảnh hưởng trực tiếp (phụ lục 1, mục 6).
- Kruskal-Wallis giả định các bài độc lập, trong khi 267 user có > 1 bài → p hơi lạc quan. Trục ý định chỉ suy từ nhãn cũ.

## 6. Mức tin cậy

| Giả thuyết | Kết quả | Mức tin cậy | Căn cứ |
|---|---|---|---|
| H1 (tập giữ lại, xác nhận) | lặp lại | **Medium** | quy tắc ghi trước (phụ lục 2, mục 7): lặp lại → Medium vì một tập giữ lại 539 bài, `popularity` chưa rõ đo gì, chỉ là tương quan; CI AUC baseline không nằm hẳn dưới 0,5 nên không hạ bậc. Medium áp cho nhận định thống kê "đặc trưng nội dung dự đoán được nhãn SMP trên user không có bài trước mốc"; ý nghĩa nội dung của nhận định (video hay tài khoản, nội dung hay thị trường) là **Low** |
| H2 | không phát hiện (dev và tập giữ lại) | **Low** | thước đo khớp beat phân biệt yếu; tập giữ lại lực thấp; M là nhãn model |
| H3 | tỷ phần khác nhau theo trục hình thức | **khám phá (Low)** | không có tiêu chí "đạt"; tỷ phần SHAP không tách được phân phối đặc trưng |
| Giả thuyết giữa/trong tài khoản (mục 7) | chưa kiểm định | **Low** | hai bộ khác đại lượng nhãn và cách chọn mẫu |

- AUC baseline trên tập giữ lại (0,533) cao hơn trên dev (0,496), điều này làm ΔAUC trên tập giữ lại nhỏ đi chứ không phồng lên.

## 7. Diễn giải

- **Chỉ tương quan.** Kết quả không cho biết thay đổi nội dung sẽ làm video vượt kỳ vọng.
- Trên SMP, đặc trưng nội dung giúp dự đoán việc một bài **vượt kỳ vọng so với quy mô tài khoản**, và mức này lặp lại trên tập giữ lại; ước lượng dev nằm trong CI của tập giữ lại (Medium).
- Dữ liệu chưa cho phép nói tín hiệu nằm ở nhóm nào: các nhóm trùng thông tin với nhau, trên tập giữ lại không nhóm nào có đóng góp riêng (bỏ nhóm khỏi all) với CI không chứa 0, và các nhóm văn bản/lời nói có embedding ngữ nghĩa trong khi nhóm hình ảnh không có. Trên dev, hình ảnh +0,021 [+0,007; +0,035] và caption/tag +0,023 [+0,007; +0,039] là hai nhóm có đóng góp riêng với CI không chứa 0 (nhóm hình ảnh gồm cả tốc độ cắt, chuyển động). Thước đo khớp beat (H2) không cho thấy tương quan (Low).
- SMP có trung bình 1,15 bài/user, nên ΔAUC của SMP về cơ bản đo khác biệt **giữa** user. Trên bộ TikTok tự thu (2.812 video / 117 tài khoản, nhãn so với chính tài khoản R-acc), tín hiệu nội dung **trong** tài khoản chưa phát hiện: ΔAUC gộp +0,0098 [-0,0284; +0,0491] (`reports/t3_h1.md`). Với nhãn theo đặc tả SMP trên bộ đó (R-smp), phần giữa tài khoản +0,090 [+0,026; +0,158], phần trong tài khoản -0,026 [-0,055; +0,003]; bản không thời lượng phần trong tài khoản -0,036 [-0,0712; -0,0006]. R-acc kiểm soát cả tuổi bài và so với chính tài khoản, nên không cùng đại lượng với nhãn SMP. Số giữa/trong tài khoản là thước đo phụ của bộ tự thu.
- **Giả thuyết (Low, chưa kiểm định):** Vì gần như mỗi user chỉ có một bài, kết quả không tách được đặc điểm của video khỏi đặc điểm của tài khoản/người tạo: đặc trưng nội dung có thể đang nhận diện loại tài khoản thường có popularity cao so với số followers. Vì vậy tín hiệu nội dung trên SMP có thể nằm nhiều ở khác biệt giữa tài khoản/người tạo (loại tài khoản, chủ đề, phong cách chung) hơn là ở việc một video cụ thể vượt các video khác của cùng tài khoản. Hai bộ khác đại lượng nhãn (`popularity` chưa rõ định nghĩa so với log lượt xem), khác cách chọn mẫu (SMP ~1 bài/user, bộ tự thu tài khoản chọn tay, followers hiện tại) và khác thời kỳ (SMP 2022-01 đến 2023-08; bộ tự thu 2025-2026), nên đây chỉ là so sánh định tính theo kế hoạch (`reports/t3_compare.md`), không gộp và không kết luận "TikTok đã thay đổi". "Chưa phát hiện" không có nghĩa là nội dung không có tác dụng.

## 8. Hạn chế

- **`popularity` chưa rõ đo gì**; có trần trên. Không đổi ra lượt xem.
- **Followers không rõ ghi lúc nào.** Nếu ghi sau khi bài lan rộng, followers có thể đã tăng nhờ chính bài đó → kỳ vọng bị đẩy lên và mức vượt kỳ vọng bị đánh giá thấp ở bài có popularity cao nhất; nếu ghi trước khi tài khoản tăng trưởng, lệch theo hướng ngược lại.
- **Video hay tài khoản:** Vì gần như mỗi user chỉ có một bài, kết quả không tách được đặc điểm của video khỏi đặc điểm của tài khoản/người tạo: đặc trưng nội dung có thể đang nhận diện loại tài khoản thường có popularity cao so với số followers.
- **Ngôn ngữ/thị trường:** đặc trưng nội dung mang cả thông tin ngôn ngữ/thị trường (biến ngôn ngữ của caption và lời nói, embedding); riêng quốc gia đăng bài đã cho AUC 0,537 trên dev (`reports/p3_caption_check.md`). Một phần tín hiệu có thể phản ánh khác biệt giữa thị trường chứ không phải nội dung.
- **Duration liên quan mạnh với nhãn** → mọi kết quả báo cả bản có và không thời lượng; kết luận theo bản có thời lượng.
- **Ngoại suy ngày đăng:** tập giữ lại đăng sau ngày dev cuối 0,0-41,2 ngày (trung bình 21,4); phần ngày đăng quy ra z trung bình +0,020 SD (lớn nhất |.| 0,052); log(followers) ngoài khoảng dev: 0 bài.
- **Tập giữ lại = user không có bài nào trong mẫu SMP trước mốc** (tài khoản có thể đã lâu năm); bài cuối kỳ có thể chưa tích luỹ đủ `popularity`. Tập giữ lại chỉ gồm user mới xuất hiện sau mốc (61 bài của user cũ bị loại), nên kết quả có thể không áp dụng cho user đã có lịch sử. Nhãn dương dưới ngưỡng dev 104/539 (19,3%).
- **Một tập giữ lại 539 bài**: CI rộng (SE bootstrap ΔAUC 0,041); không đọc thứ hạng nhóm từ tập này.
- **Những gì đã thấy trước khi mở:** P0 (`reports/p0_inventory.md`, trước khi chia dữ liệu) đã in phân vị `popularity` gộp theo quý trên cả 4.000 bài, gồm quý có tập giữ lại - chỉ là phân phối gộp, không có quan hệ đặc trưng - nhãn. File metadata đi kèm video SMP (`video_file/train/`) cũng chứa `popularity` của mọi bài, gồm tập giữ lại; code chỉ lấy thời lượng từ file này.
- **20 bài tập giữ lại nằm trong bộ 150 video Long đã gán tay** (đã xem video, không xem `popularity`). Prompt Haiku v6 và các bộ phát hiện có thể đã được chỉnh khi xem bộ video gán tay này, trong đó có các bài tập giữ lại.
- **Nhãn dạng video là nhãn VLM (Claude Haiku)**: trục hình thức/ý định cho H3 từ Haiku v3; M cho H2 từ Haiku v6 + quy tắc đặc trưng. Độ khớp với nhãn tay đo trên bộ gán tay của **một người** (`reports/p1_video_type_vlm.md`), chưa đo độ nhất quán nội bộ.
- **Sau lần mở này**, mọi dùng thêm `popularity` tập giữ lại là hậu kiểm, không có tiêu chí.
- SMP là dữ liệu 2022-01-01 đến 2023-08-31; kết quả có thể không áp dụng cho TikTok hiện nay.

## 9. Quy trình ghi trước

- **Khoá 1** (2026-12-05): sha256 của `reports/p3_final_plan.md` = `ac015a2b50a2…` ghi trong `PLAN.md` mục 7, trước H3 và trước mọi việc với tập giữ lại. Thay đổi sau khoá chỉ bằng phụ lục có ngày (`p3_final_plan_appendix.md`).
- **Khoá 2** (2026-12-05): sha256 của 19 file code và dữ liệu đầu vào thuộc đặc tả (gồm phụ lục 2, file nhãn Haiku v6, dự đoán tập giữ lại đã đóng băng; thêm 5 file ghi để tra) ghi vào `PLAN.md` mục 7 trước khi đọc `popularity` thật; lệnh mở kiểm tra lại các file đặc tả và đều khớp.
- **Hiệu chuẩn null** (phụ lục 2): 500 bộ nhãn giả; ΔAUC trung bình +0,0019 / +0,0012 (có / không thời lượng); tỷ lệ "lặp lại" nhầm 3,0% / 3,5%; tỷ lệ CI chứa 0 93,5% / 94,5% → bootstrap cặp theo user hiệu chuẩn đúng.
- **Dự đoán đóng băng:** dự đoán tập giữ lại sinh và băm trước khi đọc nhãn; lúc mở tính lại khớp (dung sai 0). Hàm fit cuối chạy trên fold 0 của dev trùng `h1_oof.parquet` (chênh 0).
- **Mở một lần:** log `logs/p3_holdout_reads.jsonl` có đúng một chuỗi start (2026-12-05T13:20:53) → h1_done → complete (2026-12-05T13:27:55); lệnh từ chối chạy lại khi đã có "complete". Quy tắc lỗi kỹ thuật theo quyết định của Long (phụ lục 2).
- **Lệch kế hoạch:** không có lệch phân tích; các chỗ kế hoạch chưa rõ và cách hiểu khi thực thi ghi ở phụ lục 1 (H3) và 2 (tập giữ lại).

## 10. Licence và trích dẫn

- Dữ liệu SMP-Video dùng cho nghiên cứu phi thương mại theo SMP Challenge Community License (xem `NOTICE`). Báo cáo này chỉ chứa số liệu tổng hợp; không chứa dữ liệu, video, đặc trưng, nhãn hay model.
- Bộ TikTok tự thu: chỉ số liệu tổng hợp, không nêu tài khoản.
- Trích dẫn bài SMP Challenge: xem mục trích dẫn trong `README.md`.

Powered by SMP Challenge
