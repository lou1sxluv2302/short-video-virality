# Short-Video Virality

**Powered by SMP Challenge**

[English](README.md)

Dự án nghiên cứu cá nhân, phi thương mại. Mọi kết quả đều là **tương quan**: không có kết luận nào nói một lựa chọn nội dung gây ra việc video lan truyền.

## Tóm tắt

- **Câu hỏi.** Yếu tố nội dung nào (kiểu dựng, đồng bộ âm thanh-hình ảnh, chữ trên màn hình và lời nói) tương quan với việc một video TikTok đạt kết quả vượt kỳ vọng **so với quy mô tài khoản**? Biến mục tiêu là "vượt kỳ vọng", không phải popularity thô.
- **Kết quả chính (Medium).** Trên SMP-Video, đặc trưng nội dung phân biệt bài vượt kỳ vọng tốt hơn khi chỉ dùng biến kiểm soát, và kết quả lặp lại trên tập giữ lại mở một lần: ΔAUC +0,155, CI95% [+0,073; +0,237]; AUC 0,69 so với 0,53 khi chỉ dùng biến kiểm soát. Mức phân biệt khiêm tốn, và vì gần như mỗi user chỉ có một bài nên không tách được video khỏi tài khoản, người tạo hay thị trường.
- **Trong cùng kênh, chưa thấy tín hiệu nội dung (Low).** Trên bộ tự thu, khi so mỗi video với các video khác của chính tài khoản đó, chưa phát hiện tín hiệu nội dung. Với nhãn kiểu SMP, tín hiệu nằm ở phần giữa các tài khoản (+0,0896), không nằm trong tài khoản (-0,0260), nên tín hiệu SMP có thể chủ yếu nằm ở cấp kênh hay người tạo.
- **Không có công thức (Low).** Không tìm được vùng giá trị hình ảnh, âm thanh hay đồng bộ A-V nào cho tín hiệu ổn định trong một kênh; không phát hiện tương tác nào trong 8 tương tác hình × âm ghi trước; cắt khớp beat không thấy lợi hay hại rõ.
- **Cách làm.** Kế hoạch phân tích ghi trước và khoá bằng sha256; tập giữ lại mở một lần, có log; dự đoán trên tập giữ lại đóng băng trước khi đọc nhãn; mỗi kết quả qua một bước phản biện riêng trước khi báo cáo; mọi con số sinh tự động từ file kết quả bằng script.

![Tổng quan: ΔAUC của H1 trên SMP-Video (dev và tập giữ lại) và trên bộ tự thu, cùng phần giữa kênh và trong kênh](reports/figures/overview.png)

*Trái: ΔAUC của tất cả nhóm nội dung so với baseline chỉ có biến kiểm soát, CI95% bootstrap. Dòng bộ tự thu dùng nhãn khác (so với chính tài khoản) nên không so sánh trực tiếp với các dòng SMP. Phải: trên bộ tự thu với nhãn kiểu SMP, phần tăng tách thành phần giữa các tài khoản và phần trong tài khoản. Hình sinh bằng `src/explain/overview_figure.py` từ file kết quả (nhãn hình tiếng Anh); số liệu ở [reports/overview_numbers.md](reports/overview_numbers.md).*

## Điều project cho thấy

1. **Lượt xem thô dễ đánh lừa.** Tài khoản lớn thường có nhiều lượt xem dù đăng gì, nên con số thô phản ánh nhiều về người đăng. Nhãn ở đây hỏi bài có vượt mức kỳ vọng theo quy mô tài khoản, ngày đăng và thời lượng hay không.
2. **Cần so trong cùng kênh.** Khi so giữa các tài khoản, đặc trưng nội dung cũng mô tả luôn tài khoản, chủ đề và thị trường. So các video của cùng một tài khoản giữ cố định tài khoản, và ở đó đến nay chưa phát hiện tín hiệu nội dung.
3. **Câu hỏi tiếp theo cần thí nghiệm (chưa làm).** Người xem có ở lại lâu hơn với video có transition dựng khớp nhạc hay không thì dữ liệu popularity quan sát không trả lời được. Cần dữ liệu thời gian xem và một thử nghiệm có kiểm soát, ví dụ A/B test trong một kênh. Đây là hướng tiếp theo.

## Trạng thái

Trạng thái hiện tại và việc tiếp theo: xem [PLAN.md](PLAN.md), mục 7.

Phân tích SMP-Video (giai đoạn P3) đã xong: tập giữ lại được mở một lần ngày 2026-12-05. Bộ thứ hai (tự thu) kiểm tra cùng câu hỏi trên bài gần đây.

## Kết quả: SMP-Video (P3, cuối)

Mọi con số dưới đây chép từ báo cáo sinh tự động; bản tổng hợp đầy đủ (bảng, hạn chế, quy trình ghi trước) ở [reports/p3_results.md](reports/p3_results.md).

**Nhãn.** Biến mục tiêu là "vượt kỳ vọng", không phải `popularity` thô. `popularity` của SMP-Video được mô hình hoá theo quy mô tài khoản (spline log followers), ngày đăng và log thời lượng; phần dư chia cho độ phân tán dự kiến ở cùng quy mô tài khoản (z), top 20% z là nhãn dương. Hồi quy và ngưỡng chỉ fit trên dữ liệu train. Chia dữ liệu: 3.400 bài phát triển / 539 bài giữ lại / 61 bài loại (`reports/p2_expected_label.md`).

**Tóm tắt.**

1. Trên SMP-Video (TikTok 2022-01 đến 2023-08), một mô hình LightGBM dùng đặc trưng nội dung (hình ảnh, âm thanh, đồng bộ âm thanh-hình ảnh, caption/tag, lời nói, chữ trên màn hình) phân biệt được bài có popularity vượt kỳ vọng so với quy mô tài khoản tốt hơn mức ngẫu nhiên. Kết quả lặp lại trên một tập giữ lại mở một lần (539 bài của user mới): AUC 0,69, so với 0,53 khi chỉ dùng biến kiểm soát; ΔAUC +0,155, CI95% [+0,073; +0,237]. Mức tin cậy: Medium theo quy tắc ghi trước.
2. Đây là tương quan và là mức phân biệt khiêm tốn. `popularity` chưa rõ đo gì (không phải lượt xem). Gần như mỗi user chỉ có một bài, nên kết quả không tách được đặc điểm của video khỏi đặc điểm của tài khoản, người tạo hay thị trường. Ý nghĩa "nội dung" của tín hiệu: Low.
3. Chưa xác định được nhóm đặc trưng nào mang tín hiệu chính: các nhóm trùng thông tin với nhau và trên tập giữ lại không nhóm nào có đóng góp riêng rõ ràng.
4. Không phát hiện tương quan giữa cắt khớp beat và mức vượt kỳ vọng ở video dựng theo nhạc (Low; thước đo khớp beat tự động phân biệt yếu, nên điều này không có nghĩa là không có tác dụng).
5. Trên bộ TikTok tự thu (2025-2026, 117 tài khoản chọn tay, nhãn khác), chưa phát hiện tín hiệu nội dung khi so một video với các video khác của chính tài khoản đó. Hai bộ khác nhau về nhãn, thời kỳ và cách chọn mẫu nên không so sánh trực tiếp (Low).

### Vì sao hai bộ dữ liệu

Hai bộ trả lời hai câu hỏi khác nhau; được đọc cạnh nhau, không bao giờ gộp.

- **SMP-Video** (4.000 bài có nhãn, 2022-2023, khoảng 1,15 bài mỗi user; nhãn: `popularity` vượt kỳ vọng so với quy mô tài khoản) so **giữa các tài khoản**. Bộ này cho thấy đặc trưng nội dung có mang tín hiệu (H1 lặp lại trên tập giữ lại), nhưng vì gần như mỗi tài khoản chỉ có một bài nên không tách được video khỏi tài khoản.
- **Bộ tự thu** (2.812 video của 117 tài khoản, khoảng 24 video mỗi tài khoản, 2025-2026; lượt xem thật) so các video **trong cùng một tài khoản**. Chưa phát hiện tín hiệu trong tài khoản (loại trừ được hiệu ứng lớn hơn khoảng 0,05-0,06 ΔAUC). Với nhãn kiểu SMP, tín hiệu nằm ở phần giữa các tài khoản (+0,0896), không nằm trong tài khoản. Điều này định hướng cách đọc kết quả SMP: tín hiệu có thể chủ yếu nằm ở cấp tài khoản hay người tạo (Low).
- Ví dụ: SMP giống điều tra nhiều nhà hàng khác nhau, mỗi nhà hàng một lần, để thấy nhà hàng đông khách khác các nhà hàng còn lại ở điểm nào; bộ tự thu giống theo dõi cùng các nhà hàng qua thời gian, để hỏi một nhà hàng có đông khách hơn vào những ngày làm khác đi hay không.

Giới hạn: hai bộ khác nhau về nhãn, thời kỳ và cách chọn mẫu (117 tài khoản chọn tay, 55 trong số đó tìm qua hashtag edit/transition, [reports/overview_numbers.md](reports/overview_numbers.md)), nên phân tích riêng, không gộp; bộ tự thu có lực thấp với hiệu ứng nhỏ.

### Giả thuyết (SMP-Video)

| Giả thuyết | Kết quả | Mức tin cậy | Nguồn |
|---|---|---|---|
| **H1** - đặc trưng nội dung thêm tín hiệu ngoài biến kiểm soát (tập giữ lại, xác nhận) | Lặp lại. ΔAUC (mọi nhóm nội dung so với baseline chỉ biến kiểm soát) +0,155, CI95% [+0,073; +0,237]; không thời lượng +0,138 [+0,051; +0,225]. Tiêu chí ghi trước: CI không chứa 0 và ΔAUC ≥ 0,01. Bootstrap theo user, 2.000 lần. | Medium | [p3_results.md](reports/p3_results.md), `reports/p3_holdout.md` |
| H1 trên tập phát triển (kiểm định chéo 5 fold theo user) | ΔAUC +0,156 [+0,123; +0,188]; không thời lượng +0,128 [+0,095; +0,162]. Ước lượng dev nằm trong CI của tập giữ lại. | Medium | `reports/p3_h1.md` |
| **H2** (ghi trước) - trong video dựng theo nhạc, cắt khớp beat tương quan với z | Không phát hiện. Độ dốc của `beat_cut_R` tại M = 1: dev +0,160 z [-0,239; +0,586] (2.059 video); tập giữ lại +0,018 [-1,211; +1,226] (341 video, lực thấp). | Low | `reports/p3_h2.md`, `reports/p3_holdout.md` |
| H3 (khám phá) - mô hình dựa vào các nhóm đặc trưng khác nhau theo dạng video | Tỷ phần tầm quan trọng SHAP khác nhau theo hình thức video (6/6 nhóm có ε² ≥ 0,01), ít hơn nhiều theo ý định (1/6). Khác biệt lớn nhất (lời nói) một phần là cơ học: đặc trưng lời nói gần như trống ở video không lời. Không phải bằng chứng về "ngữ pháp" riêng cho từng dạng video. | Low | `reports/p3_h3.md` |

Cách đọc H2: thước đo khớp beat chỉ phân biệt yếu video khớp beat rõ với video không khớp (AUC 0,73, CI95% [0,50; 0,94] trên 25 video gán tay, `reports/p3_beat_validation.md`), nên tương quan thật có thể bị pha loãng. "Không phát hiện" không có nghĩa là "không có tác động".

**Ghi trước.** Kế hoạch P3 cuối được khoá bằng sha256 trước H3 và trước khi đụng tới tập giữ lại; code và dữ liệu đầu vào của lượt mở được khoá bằng bộ hash thứ hai; dự đoán tập giữ lại được đóng băng trước khi đọc nhãn; kiểm hiệu chuẩn null bằng nhãn giả để kiểm CI bootstrap; log chạy ngăn mở tập giữ lại lần hai (hash ở [PLAN.md](PLAN.md), mục 7).

## Kết quả: bộ TikTok tự thu (dataset thứ hai)

Một kiểm tra riêng trên bài đăng gần đây. Bộ này phân tích riêng và **không bao giờ trộn** với SMP-Video. Chỉ công bố kết quả tổng hợp; dữ liệu, đặc trưng và nhãn không chia sẻ.

**Dữ liệu.** 2.812 video TikTok công khai đăng từ 2025-05-01 đến 2026-10-31 của 117 tài khoản chọn tay. Vì tài khoản được chọn tay, bộ này **không đại diện cho TikTok**.

**Thiết kế.** Kế hoạch phân tích được ghi trước và khoá bằng sha256 ngày 2026-12-05, trước khi xem bất kỳ quan hệ nào giữa nhãn và đặc trưng. Bản kế hoạch không công bố vì có tên tài khoản; các điểm làm rõ khi thực thi nằm ở [reports/analysis_plan_tiktok_self_appendix.md](reports/analysis_plan_tiktok_self_appendix.md). Nhãn chính **R-acc** tính theo chính tài khoản: log lượt xem của video so với trung vị các bài lân cận theo thời gian của cùng tài khoản, chỉnh theo thời lượng và tuổi bài; top 20% trong từng fold train là nhãn dương ([reports/t2_labels.md](reports/t2_labels.md)). Kiểm định: kiểm định chéo 5 fold theo tài khoản; CI95% từ bootstrap theo tài khoản (2.000 lần); LightGBM cùng tham số như SMP, không tinh chỉnh trên bộ này. Không có tập giữ lại.

| Câu hỏi | Kết quả | Mức tin cậy | Nguồn |
|---|---|---|---|
| **H1-acc** (phân tích chính ghi trước) - đặc trưng nội dung có giúp đoán video vượt mức thường của chính tài khoản không? | Chưa phát hiện. ΔAUC gộp (mọi nhóm nội dung so với baseline chỉ biến kiểm soát) = +0,0098, CI95% [-0,0284; +0,0491]; ΔAUC trung bình theo tài khoản +0,0075 [-0,0329; +0,0446]; không thời lượng +0,0003 [-0,0404; +0,0417]. Hiệu ứng nhỏ nhất phát hiện được (lực 80%) 0,056. Qua 5 cách chia fold, cận trên CI lên tới +0,0599, nên dữ liệu loại trừ được hiệu ứng lớn hơn khoảng 0,05-0,06; không loại trừ được hiệu ứng nhỏ hơn nằm trong CI. | Low | [t3_h1.md](reports/t3_h1.md), [t3_sensitivity.md](reports/t3_sensitivity.md) |
| Đối chứng dương (khám phá, quyết định sau khi xem H1) - đường ống có phát hiện được tín hiệu trong tài khoản biết trước không? | Tín hiệu nội dung nhân tạo tiêm vào nhãn được phát hiện ở 2/3 tổ hợp ngẫu nhiên khi ΔAUC trung bình +0,0447 và 3/3 khi +0,1149: lực vừa phải, khớp hiệu ứng nhỏ nhất phát hiện được. Chỉ kiểm tra đúng kiểu tín hiệu này (tuyến tính, thuần trong tài khoản). | Medium | [t3_positive_control.md](reports/t3_positive_control.md) |
| H1-smp (phụ) - cùng câu hỏi với nhãn kiểu SMP (kỳ vọng theo followers, trên log lượt xem) | Dương nhưng CI chứa 0: +0,0396 [-0,0109; +0,0926]. Tín hiệu nằm ở **giữa** các tài khoản (+0,0896 [+0,0256; +0,1585]), không thấy trong tài khoản (-0,0260 [-0,0547; +0,0034]), tức là phản ánh loại tài khoản và chủ đề. | Low-Medium | [t3_h1.md](reports/t3_h1.md) |
| H2 (phụ, lực thấp) - cắt khớp beat trong video dựng theo nhạc | Không phát hiện. Độ dốc của `beat_cut_R` tại M = 1: +0,075 z [-0,271; +0,409]; 1.711 video của 113 tài khoản. Thước đo khớp beat yếu (xem "Cách đọc H2" ở phần SMP). | Low | [t3_h2.md](reports/t3_h2.md) |
| So sánh với SMP (mô tả, chỉ nhãn kiểu SMP) | H1 cùng hướng nhưng nhỏ hơn: ΔAUC +0,0396 so với SMP +0,1557 (khác biệt -0,1161 [-0,1772; -0,0546]). Không đủ tiêu chí ghi trước để gọi là "không nhất quán với SMP". | Low | [t3_compare.md](reports/t3_compare.md) |

Cách đọc H1-acc: "chưa phát hiện" **không** có nghĩa là nội dung không có tác dụng hay kiểu dựng không quan trọng; nó có nghĩa là nếu có tác dụng lên việc vượt mức thường của chính tài khoản thì nhiều khả năng nhỏ hơn khoảng 0,05-0,06 AUC. Mức tin cậy là Low vì quy tắc bền ghi trước hạ một bậc khi từ 3 độ nhạy trở lên không bền (ở đây 7/13). Việc hạ bậc mang tính cơ học: ước lượng chỉ khoảng 0,01 nên dao động nhỏ cũng kích hoạt quy tắc, còn kết luận nhị phân giữ nguyên ở 16/16 độ nhạy đơn ([t3_sensitivity.md](reports/t3_sensitivity.md)).

Cách đọc phần so sánh: một phần khoảng cách là do cấu trúc. SMP có khoảng 1,15 bài/user nên ΔAUC của SMP về cơ bản là khác biệt giữa các user, còn bộ này có nhiều bài mỗi tài khoản. Phép so sánh không tách được thời gian khỏi khác biệt về lấy mẫu và thước đo, nên **không** cho thấy TikTok đã thay đổi theo thời gian. AUC của R-acc không bao giờ đặt cạnh AUC của SMP: R-acc đã trừ chủ đề của tài khoản theo thiết kế.

Nhìn chung, kết quả phù hợp với (nhưng không kiểm định) ý tưởng rằng tín hiệu nội dung ở SMP một phần phản ánh khác biệt giữa tài khoản hoặc người tạo, hơn là việc một video vượt các video khác của chính tài khoản. Hai bộ khác nhau về nhãn, thời kỳ và cách chọn mẫu. Mọi quan hệ đều là tương quan.

Hạn chế riêng của bộ này: tài khoản chọn tay, một bộ dữ liệu với chỉ 117 đơn vị độc lập; followers ghi lúc sàng lọc, không phải lúc đăng; điểm dựng theo nhạc M dùng nhãn Haiku chưa kiểm bằng gán tay trên bộ này (κ 0,75 đo trên SMP, [t3_h2.md](reports/t3_h2.md)); đối chứng dương được thêm sau khi đã thấy kết quả chính.

## Vùng tham chiếu thực hành (khám phá)

Một phân tích khám phá tiếp theo hỏi xem đặc trưng hình ảnh, âm thanh hay đồng bộ A-V có vùng giá trị thực hành nào đi kèm việc vượt kỳ vọng không. Trước hết xét giữa các tài khoản trên tập phát triển của SMP-Video, sau đó xét trong từng tài khoản ở bộ tự thu. Kế hoạch được khoá bằng sha256 trước lượt chạy thật. Báo cáo đầy đủ sinh tự động, gồm mọi bảng, hạn chế và các sửa đổi sau lượt chạy, ở [reports/practical_ranges.md](reports/practical_ranges.md). Ở đây không đưa ngưỡng số nào vì ranh giới các vùng là dẫn xuất từ dữ liệu SMP.

1. Trên SMP, ở mức giữa các tài khoản, video tối hơn, tương phản thấp, không có mặt người, không có chữ hay lời nói gắn với tỷ lệ vượt kỳ vọng cao hơn khoảng 5-9 điểm %. Đây là dấu vết của kiểu nội dung hoặc kênh, không phải ngưỡng để chỉnh (tin cậy Low).
2. "Không có mặt người" lặp lại trên tập giữ lại của SMP nhưng ngược chiều ở bộ tự thu, nên nhiều khả năng phụ thuộc thể loại và quần thể kênh.
3. Chỉ số khớp cắt-beat thô thấp đi kèm vượt kỳ vọng, nhưng chỉ số này phụ thuộc số lần cắt. Một hậu kiểm không ghi trước cho thấy tín hiệu đi theo số lần cắt. Khi chỉ số đã hiệu chỉnh theo số cắt, mức khớp beat không đi kèm khác biệt rõ. Kết quả này không cho thấy cắt lệch nhạc tốt hơn và không thay kết luận H2.
4. Không phát hiện tương tác hình ảnh × âm thanh nào trong 8 cặp ghi trước. Dữ liệu chỉ loại trừ được các tương tác lớn (khoảng trên 10-20 điểm %).
5. Trong cùng một kênh, không đặc trưng hình ảnh, âm thanh hay đồng bộ nào cho tín hiệu đủ tin cậy. Riêng video dài hơn mức thường của kênh có tín hiệu yếu và không ổn định (Low).

| Dùng được (gợi ý để thử, không phải công thức) | Không dùng được |
|---|---|
| Biết rằng kênh "thẩm mỹ, không lời, không mặt" ở SMP thường vượt kỳ vọng (định vị kênh) | Chỉnh độ sáng, tương phản, bão hoà của một video để nó lan toả hơn |
| Tự thử A/B về thời lượng trên kênh của mình | Coi "dài hơn = tốt hơn" là quy tắc (ở SMP, giữa các tài khoản, chiều ngược lại) |
| Biết rằng dữ liệu chưa thấy lợi ích hay tác hại rõ của việc cắt đúng beat | "Cắt lệch nhạc tốt hơn" |
| Biết rằng tương tác hình × âm, nếu có, nhỏ hơn khoảng 10-20 điểm % | Bất kỳ ngưỡng số nào |
| | Bỏ mặt người, chữ hay lời nói vì "dữ liệu bảo vậy" |

Các vùng của SMP là bản đồ giữa các tài khoản: chỉ mô tả, lực chưa đủ để kiểm trong một kênh. Mọi kết quả đều là tương quan.

## Phương pháp tóm tắt

- **Đặc trưng** theo nhóm: hình ảnh (tốc độ cắt, độ dài cảnh, chuyển động, độ sáng, khuôn mặt), âm thanh (onset, độ lớn, tỷ lệ lời nói/nhạc, tempo đa ứng viên), đồng bộ A-V (khoá pha cắt-beat, độ lệch cắt-beat, cường độ onset tại điểm cắt, tương quan chéo A-V), metadata caption, lời nói (ASR), chữ trên màn hình (OCR). Video có ít hơn 3 cắt nhận NaN kèm cờ cho các đặc trưng dựa trên cắt, không gán 0.
- **Dạng hình thức và "dựng theo nhạc"** do Claude Haiku (Anthropic API) gán, kiểm chứng với 150 video gán tay bởi một người (κ 0,75 cho câu hỏi dựng theo nhạc, `reports/p3_h2.md`).
- **Kiểm định**: kiểm định chéo theo user; hồi quy tạo nhãn và ngưỡng fit trong từng fold train; báo cáo cả bản có và không có thời lượng.

## Hạn chế

- Ban tổ chức chưa xác nhận `popularity` của SMP-Video đo gì, nên không đổi ra lượt xem. `popularity` còn có trần (khoảng 13,35, `reports/p2_expected_label.md`), làm dồn nén tài khoản lớn.
- Không rõ followers được ghi nhận lúc nào; có thể đã tăng nhờ chính video đó.
- Nhãn tay do một người gán; nhãn hình thức và dựng theo nhạc ở quy mô lớn do LLM (Haiku) gán, có sai số đo.
- Đã loại một đặc trưng rò rỉ (`suggested_words`, từ gợi ý tìm kiếm do TikTok sinh); không loại trừ được rò rỉ ẩn khác.
- SMP-Video gần như mỗi user chỉ có một bài, nên đặc trưng nội dung có thể phần nào nhận diện loại tài khoản hoặc người tạo, và một phần tín hiệu có thể phản ánh khác biệt ngôn ngữ/thị trường (riêng quốc gia đã cho AUC 0,537 trên tập phát triển, `reports/p3_caption_check.md`).
- Tập giữ lại SMP chỉ là một bộ 539 bài của user không có bài nào trong mẫu SMP trước mốc; kết quả có thể không áp dụng cho user đã có lịch sử đăng bài.
- Dữ liệu quan sát: chỉ là tương quan, có thể bị nhiễu bởi chủ đề, loại tài khoản và quốc gia.

## Dữ liệu, giấy phép và quyền riêng tư

- **SMP-Video** ([Hugging Face](https://huggingface.co/datasets/smpchallenge/SMP-Video), cần xin quyền) dùng theo SMP Challenge Community License; xem [NOTICE](NOTICE). Repo **không** chứa dữ liệu SMP, video, đặc trưng trích xuất, model đã train hay ảnh chụp video. Muốn chạy lại, bạn cần tự xin quyền truy cập dataset.
- **Bộ TikTok tự thu**: 2.812 video công khai của 117 tài khoản (tài khoản thị trường Việt Nam và tiếng Anh, cùng một số ngôn ngữ khác), đăng từ 2025-05-01 đến 2026-10-31. Bộ này thu cho nghiên cứu phi thương mại và **không phân phối lại**: không công bố video, metadata, danh sách tài khoản hay báo cáo theo từng tài khoản; mã thu thập không có trong repo. Chỉ báo cáo kết quả tổng hợp. Video được tải với khối lượng nhỏ, chỉ cho nghiên cứu này; ai thu dữ liệu tương tự phải tự tuân thủ Điều khoản dịch vụ của TikTok và luật nơi mình ở.
- **Giấy phép code**: code trong repo theo MIT License ([LICENSE](LICENSE)). Giấy phép này không áp dụng cho dữ liệu SMP, dữ liệu TikTok hay model của bên thứ ba.
- **Model huấn luyện sẵn của bên thứ ba** và giấy phép: xem [NOTICE](NOTICE). Không thấy model nào dùng giấy phép phi thương mại, nhưng model card của CLIP giới hạn ở mục đích nghiên cứu, và chưa xác minh được giấy phép của trọng số EasyOCR và model sentiment cardiffnlp.

## Bối cảnh: luận văn cũ

Dự án khởi động lại từ luận văn thạc sĩ của tác giả, dự báo nhãn watch time 3 lớp trên SnapUGC. Dataset và nhãn khác nhau nên kết quả luận văn **không so sánh trực tiếp** được với dự án này. Bài học mang sang: đặc trưng tempo librosa suy biến, đặc trưng màu là hằng số, bảng số liệu không khớp dữ liệu - vì vậy mọi con số ở đây đều sinh từ file kết quả.

## Chạy lại (Windows, Python 3.11, GPU NVIDIA)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
hf auth login                              # tài khoản đã được cấp quyền SMP-Video
$env:PYTHONUTF8 = "1"
python -m src.check_env                    # kiểm tra GPU
python -m src.extract.run_all --all        # trích xuất đặc trưng (chạy tiếp được)
python -m src.model.features               # bảng mô hình
python -m src.labeling.expected_label      # nhãn + chia dữ liệu -> reports/p2_expected_label.md
python -m src.model.h1_ablation            # -> reports/p3_h1.md
python -m src.model.h2_beat                # -> reports/p3_h2.md
python -m src.model.p3_h3 --plan-locked    # -> reports/p3_h3.md
python -m src.explain.p3_results           # -> reports/p3_results.md (từ file kết quả)
```

Lượt mở tập giữ lại (`python -m src.model.p3_holdout --plan-locked`) chỉ chạy một lần: lệnh từ chối chạy lại khi log đã ghi một lượt hoàn tất.

Phân tích bộ TikTok tự thu (`src.labeling.t2_labels`, `src.model.t3_*`) cần dữ liệu TikTok cục bộ, vốn không phân phối, nên không chạy lại được từ repo này.

Quy trình và kiểm tra: [WORKFLOW.md](WORKFLOW.md). Thuật ngữ: [CONTEXT.md](CONTEXT.md). Kế hoạch và giả thuyết: [PLAN.md](PLAN.md).

## Trích dẫn

Dữ liệu từ SMP Challenge. Vui lòng trích dẫn:

> Bo Wu, Peiye Liu, Wen-Huang Cheng, Bei Liu, Zhaoyang Zeng, Jia Wang, Qiushi Huang, Jiebo Luo. 2023. SMP Challenge: An Overview and Analysis of Social Media Prediction Challenge. In *Proceedings of the 31st ACM International Conference on Multimedia (MM '23)*, 9651-9655. https://doi.org/10.1145/3581783.3613853

Tác giả: Đỗ Đăng Long (Leo). Dự án portfolio phi thương mại.
