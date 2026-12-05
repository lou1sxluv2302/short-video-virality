# Giải thích dễ hiểu: kế hoạch phân tích bộ tự thu và bản rà soát

Soạn: 2026-12-05. Tài liệu đọc thêm, **không phải kế hoạch**, không băm, không khoá. Nguồn: `reports/analysis_plan_tiktok_self.md` (kế hoạch, bản nháp 2026-12-04) và `reports/analysis_plan_tiktok_self_review.md` (spec rà soát). Không ghi tên tài khoản.

Thứ tự đọc: mục 1 (vì sao phải khoá kế hoạch) → mục 2 (kế hoạch nói gì) → mục 3 (6 lỗi phải sửa) → mục 4 (14 mục nên sửa) → mục 5 (4 câu anh cần trả lời). Thuật ngữ ở cuối.

---

## 1. Bức tranh lớn

**Đang ở đâu.** Bộ tự thu đã xong phần dữ liệu: 2.812 video có hình, 117 tài khoản có video trong khung, đủ mọi đặc trưng và nhãn Haiku. **Chưa tính nhãn "vượt kỳ vọng"** và chưa ai xem đặc trưng nào đi cùng video nổi.

**Vì sao phải viết kế hoạch rồi khoá trước.** Khi đã thấy dữ liệu, rất dễ vô tình chọn cách phân tích cho ra kết quả đẹp (đổi ngưỡng, bỏ vài tài khoản, thêm một biến...). Mỗi lựa chọn nhỏ đều "hợp lý", nhưng cộng lại thì kết quả không còn đáng tin. Đây gọi là *khu vườn lối rẽ* (garden of forking paths). Cách chống: viết sẵn mọi lựa chọn, băm file (sha256 + ngày) để chứng minh không sửa sau. Mọi thứ làm thêm sau đó đều gắn nhãn "khám phá".

**Vì sao có bản rà soát.** Hai agent đọc kế hoạch độc lập: `plan-reviewer` đối chiếu với dữ liệu/code thật, `critic` tìm điểm yếu thống kê. Họ thấy 6 lỗi phải sửa (nếu không sửa thì kết quả có thể sai hoặc bị chất vấn) và 14 mục nên sửa (làm kết quả chặt hơn).

---

## 2. Kế hoạch gốc nói gì

### 2.1. Ba mục tiêu
1. **Lặp lại** H1/H2 của SMP trên video 2025-2026: kết quả có cùng hướng không.
2. **Câu hỏi mới (chính):** video có vượt **chính tài khoản của nó** không. SMP không làm được vì gần như mỗi tài khoản chỉ có 1 bài; bộ tự thu có ~27 bài/tài khoản nên làm được.
3. **Mô tả** khác biệt hai giai đoạn (chỉ mô tả, không kết luận "TikTok đã thay đổi").

### 2.2. Nhãn chính R-acc - "video này có hơn mức thường của tài khoản không"

Ví dụ: một tài khoản thường được ~50.000 lượt xem/video. Video i được 200.000.

| Bước | Làm gì | Ví dụ |
|---|---|---|
| 1. Tập tham chiếu | Lấy mọi bài của tài khoản trong cửa sổ (kể cả bài ảnh, bài không rút mẫu), đã đăng ≥ 30 ngày | ~40 bài |
| 2. Mức thường m_i | Trung vị log10(lượt xem) của 30 bài **gần video i nhất theo ngày đăng** (bỏ chính i). Dùng "gần theo thời gian" vì tài khoản lớn dần trong 18 tháng | m = log10(50.000) = 4,7 |
| 3. Độ dao động s_a | Tài khoản này thường lệch khỏi mức thường bao nhiêu (MAD × 1,4826) | s_a = 0,3 (tức hay lệch khoảng ×2) |
| 4. Độ lệch chuẩn hoá d_i | (log10 lượt xem - m) / s_a | (5,3 - 4,7) / 0,3 = **2,0** |
| 5. Trừ phần kỳ vọng | Video dài hơn hoặc cũ hơn tự nhiên có lượt xem khác → hồi quy d theo thời lượng và tuổi bài, lấy phần dư → z_acc | |
| 6. Gán nhãn | z_acc nằm trong top 20% → "vượt kỳ vọng" | |

**Vì sao chia cho s_a (bước 3).** Có tài khoản lượt xem rất đều, có tài khoản lúc 5.000 lúc 2 triệu. Nếu không chia, tài khoản "thất thường" sẽ chiếm phần lớn nhãn dương. Khi đó mô hình học "đây là kiểu tài khoản thất thường" thay vì "đây là video vượt chính mình".

### 2.3. Nhãn so sánh R-smp
Làm y như SMP: so video với các video khác **có cùng quy mô followers** (không so với chính tài khoản). Dùng để đặt cạnh kết quả SMP. Khác SMP ở chỗ: SMP dùng `popularity` (chưa rõ định nghĩa), bộ này dùng log lượt xem → cùng dạng, khác đại lượng.

### 2.4. Các giả thuyết

| Tên | Hỏi gì | Vai trò |
|---|---|---|
| **H1-acc** | Thêm đặc trưng nội dung (hình, âm, A-V, text) có giúp đoán video vượt chính tài khoản tốt hơn chỉ dùng biến kiểm soát không? Đo bằng ΔAUC = AUC(mọi đặc trưng) - AUC(chỉ kiểm soát) | **Tuyên bố chính** |
| H1-smp | Như trên nhưng với nhãn R-smp | Kiểm tra nhất quán với SMP |
| H2 | Trong video dựng theo nhạc, cắt khớp beat có đi cùng video vượt chính tài khoản không? | Phụ, lực thấp |
| H3 | Nhóm đặc trưng nào quan trọng hơn ở từng dạng video | Khám phá |

**Dự đoán ghi trước:** ΔAUC của H1-acc sẽ **nhỏ hơn nhiều** so với SMP (+0,156). Lý do: phần lớn tín hiệu ở SMP là "video về chủ đề gì" (caption). So với chính tài khoản thì chủ đề gần như cố định, nên phần đó bị trừ đi.

### 2.5. Cách tính
- **Chia fold theo tài khoản** (GroupKFold 5 fold): mọi video của một tài khoản nằm cùng phía train hoặc test, để mô hình không "nhớ mặt" tài khoản.
- **Khoảng tin cậy (CI)** bằng bootstrap theo tài khoản: rút lại tài khoản (không rút từng video) 2.000 lần. Video cùng tài khoản giống nhau, nên đơn vị độc lập thật là **117 tài khoản**, không phải 2.812 video.
- Tham số LightGBM giữ như SMP, không tinh chỉnh.
- **Không tách tập giữ lại** (D-T2): cách làm đã cố định từ SMP, không chọn mô hình trên bộ này. Tách thêm 15-20% tài khoản thì mất lực.

### 2.6. Phân tích độ nhạy
Chạy lại khi bỏ từng nhóm có thể gây nhiễu (bỏ thời lượng; chỉ tầng s1; bỏ tài khoản pilot; bỏ tài khoản tìm qua hashtag dựng; bỏ tài khoản đăng lại/tổng hợp; giả lập sai số làm tròn lượt xem...). Kết luận chính không đổi theo độ nhạy, nhưng độ nhạy cho biết kết luận có "bền" không.

---

## 3. Sáu lỗi phải sửa (S-1..S-6)

### S-1. Đang đo "trong tài khoản" hay "giữa tài khoản"? (quan trọng nhất)

**Vấn đề.** Ngưỡng top 20% lấy **chung cho cả bộ**. Dù đã so với chính tài khoản, tỷ lệ nhãn dương vẫn có thể rất khác nhau: ví dụ tài khoản A có 40% video dương, tài khoản B chỉ 5%. Nếu tài khoản kiểu A có chung một phong cách (vd. dựng chuyển cảnh), mô hình học được "phong cách này → dương". ΔAUC sẽ dương, nhưng điều nó đo là **"kiểu tài khoản nào hay có cú nổi"**, chứ không phải **"trong cùng một tài khoản, video nào nổi hơn"**. Đó là hai câu trả lời khác nhau cho người làm nội dung.

Chia fold theo tài khoản không chặn được điều này: mô hình không cần nhớ tài khoản cụ thể, chỉ cần nhận ra phong cách.

**Sửa.** Ghi trước hai thước đo:
- **AUC trung bình theo tài khoản:** với từng tài khoản (có cả video dương lẫn âm), mô hình có xếp đúng video nổi lên trên video không nổi của **chính tài khoản đó** không; lấy trung bình có trọng số.
- **Tách AUC làm hai phần:** phần *giữa* (chỉ dùng dự đoán trung bình của từng tài khoản) và phần *trong* (dự đoán trừ đi trung bình tài khoản).

Chỉ được viết "nội dung giúp đoán video vượt chính tài khoản" khi **CI của phần trong không chứa 0**.

**Không sửa thì sao:** kết quả chính có thể bị diễn giải sai hoàn toàn, và reviewer nào cũng sẽ hỏi câu này đầu tiên.

### S-2. Nhãn R-acc chưa ghi đủ chi tiết
Còn bỏ ngỏ: spline có mấy nút, đặt ở đâu; bước chia độ phân tán dùng biến gì; tài khoản có ít hơn 31 bài tham chiếu thì sao; 47 bài tham chiếu thiếu `duration` xử lý thế nào. Mỗi chỗ bỏ ngỏ là một "lối rẽ" có thể chọn sau khi thấy dữ liệu.
**Sửa:** ghi rõ từng mục (đề xuất: tài khoản ít bài thì dùng mọi bài khác, tối thiểu 12, không loại) và **viết xong `acc_label.py` trước khi băm**, để code chính là đặc tả.

### S-3. Sàn của s_a dùng cả tài khoản trong fold test
Kế hoạch lấy sàn = phân vị 10% của s_a **trên mọi tài khoản**, tức có cả tài khoản sẽ dùng để kiểm tra. Đây là rò rỉ nhỏ (thông tin từ tập test chạm vào cách làm nhãn).
**Sửa:** dùng hằng số ghi trước (đề xuất 0,10 log10, tương đương dao động ~26%), hoặc tính trong fold train.

### S-4. s_a đang lẫn tăng trưởng với dao động
Nếu tính s_a trên log lượt xem thô của cả 18 tháng, một tài khoản đi từ 10.000 lên 1 triệu lượt xem/video sẽ có s_a rất lớn. Nhưng đó là **tài khoản lớn lên**, không phải lượt xem thất thường. Chia cho s_a quá lớn sẽ làm mọi video của tài khoản đó khó thành dương.
**Sửa:** s_a = 1,4826 × MAD của (log lượt xem - mức thường cục bộ m), tức đo độ lệch **sau khi đã trừ xu hướng**.

### S-5. Mục 5 cho phép sửa nhãn sau khi xem, không có điều kiện
Kế hoạch viết "nếu phải sửa định nghĩa nhãn ở bước mô tả thì sửa và ghi lý do". Câu này mở cửa cho mọi lối rẽ.
**Sửa:** ghi trước **khi nào** được sửa (vd. một tài khoản chiếm > 10% nhãn dương; hoặc tỷ lệ dương theo nhóm s_a nằm ngoài 10-30%) và **sửa thành gì** (chỉ một phương án, lấy từ độ nhạy 8). Mọi lần sửa là phụ lục có ngày, làm trước H1. Bước mô tả nhãn không được nhìn đặc trưng nội dung.

### S-6. Video "mồi" chưa được tách
Nhiều tài khoản được tìm thấy qua tìm hashtag #transition_trend, #montage. Tìm hashtag trên TikTok thường hiện **video đang nổi**, nên video giúp anh tìm ra tài khoản rất có thể là video nổi nhất của tài khoản, và cũng chính là video dựng chuyển cảnh. Hệ quả: "dựng chuyển cảnh" và "vượt chính tài khoản" dính nhau do **cách chọn mẫu**, không phải do nội dung.
**Sửa:** thêm độ nhạy bỏ video có caption chứa đúng các hashtag dùng để tìm tài khoản (xác định chỉ bằng caption, máy làm được).

---

## 4. Mười bốn mục nên sửa (N-1..N-14)

| # | Giải thích dễ hiểu | Sửa |
|---|---|---|
| N-1 | Lượt xem thu trong ~1 ngày, nên "ngày đăng" = hằng số - "tuổi bài". Đưa cả hai vào mô hình là thừa (trùng thông tin) | R-acc/baseline dùng log(tuổi bài); R-smp dùng ngày đăng như SMP |
| N-2 | Các nhóm tài khoản cho độ nhạy (pilot, hashtag, chọn tay...) đang nằm trong ghi chú chữ, máy không lọc được. Nhãn "manual" phủ 97/132 tài khoản nên gần như vô nghĩa | Thêm cột `entry_route` vào `accounts.csv` trước khi băm. Thêm độ nhạy "chỉ tài khoản từ danh sách A:users" (~23 tài khoản) |
| N-3 | Quy tắc cũ "≥ 3 độ nhạy làm CI chứa 0 thì hạ tin cậy" là bất công: bỏ bớt tài khoản thì CI tự rộng ra, dù hiệu ứng không đổi | "Không bền" = ước lượng **đổi dấu hoặc giảm > 50%**. Ghi số tài khoản còn lại ở từng độ nhạy |
| N-4 | Ước tính "máy < 1 giờ" sai: 10 độ nhạy × 3 phân tích × nhiều mô hình × 2.000 bootstrap × 100 lần làm tròn ra hàng chục giờ | Độ nhạy chỉ chạy `all` và `baseline`; lặp làm tròn 20 lần, chỉ cho H1-acc và H2. Ghi khoảng làm tròn theo độ lớn (10k-100k tròn hàng trăm; 1M-10M giữ 2 chữ số có nghĩa) |
| N-5 | AUC chỉ nhìn đúng/sai qua ngưỡng 20%, bỏ phí thông tin "vượt nhiều hay ít" | Thêm Δρ (Spearman) giữa dự đoán và z, CI theo tài khoản. Nếu Δρ và ΔAUC mâu thuẫn thì theo ΔAUC |
| N-6 | Chưa ghi trước nếu "không thấy gì" thì nói thế nào | Ghi MDE (hiệu ứng nhỏ nhất đủ lực phát hiện với 117 tài khoản). CI chứa 0 thì viết "loại trừ được ΔAUC lớn hơn cận trên X", không viết "không có tác dụng" |
| N-7 | Chia fold một lần có yếu tố may rủi | Lặp GroupKFold với 5 seed (42-46), báo cáo dao động |
| N-8 | "Lặp lại SMP" đang định nghĩa quá lỏng (chỉ cần cùng dấu) | Đổi thành "kiểm tra nhất quán": ước lượng của SMP có nằm trong CI bộ mới không. Nêu rõ followers ghi lúc sàng lọc, số đơn vị độc lập ~117 |
| N-9 | Code hiện chỉ chạy cho SMP | Bộ tải dữ liệu tự thu; đường dẫn nhãn/kết quả theo `SVV_DATASET`; file fold theo tài khoản (seed 42) tạo và băm cùng kế hoạch; sửa vài chỗ đang gắn cứng vào SMP. Thứ tự: tổng quát hoá → chạy lại SMP phải khớp từng chữ số → devcheck → file fold |
| N-10 | H3 dùng nhãn Haiku v6, chưa kiểm bằng gán tay trên bộ mới | Ghi rõ H3 chỉ là khám phá |
| N-11 | Dễ có người đặt AUC hai bộ cạnh nhau rồi so | Ghi: không gộp, không so AUC tuyệt đối giữa bộ/nhãn, không để chung cột/biểu đồ; chỉ so **hướng** ΔAUC. AUC của R-acc thấp hơn là dự kiến |
| N-12 | Có ~60 khoảng tin cậy, thế nào cũng có vài cái "có ý nghĩa" do ngẫu nhiên | Chỉ H1-acc là tuyên bố chính; mọi dòng khác gắn nhãn phụ/khám phá ngay trong bảng |
| N-13 | Thêm vài độ nhạy hợp lý | Tập tham chiếu chỉ gồm video (bỏ bài ảnh); cửa sổ lân cận theo ngày (±45 ngày) thay cho 30 bài; mục 5 báo số bài tham chiếu và khoảng ngày theo tài khoản |
| N-14 | Sửa vặt | Đính chính số ngách/hashtag (kế hoạch ghi ~63 tài khoản qua hashtag, đúng là 55; số ngách đang là của 132 thay vì 117 tài khoản); H2 với z_acc là bản "không followers"; ghi D-T và trạng thái vào file **trước** khi băm, sau đó chỉ được thêm phụ lục |

**Một đính chính từ phiên trước:** câu "thêm dữ liệu chủ yếu làm hẹp CI" là sai. Hai bộ không gộp, nên CI của SMP giữ nguyên. CI của bộ tự thu tính trên 117 tài khoản, nhiều khả năng **rộng hơn** SMP (~3.400 user).

---

## 5. Bốn câu anh cần trả lời

### Câu 1 - Có sửa kế hoạch theo S-1..S-6 và N-1..N-14 không?
- **Đồng ý toàn bộ (tôi đề xuất):** tốn thêm ~1-2 ngày code (chủ yếu N-9 và `acc_label.py`); kết quả đủ chặt để đưa vào portfolio.
- **Chỉ S-1..S-6:** nhanh hơn, nhưng thiếu MDE (N-6) và chia fold 5 seed (N-7). Khi H1-acc ra "không phát hiện" thì khó diễn giải.

Sau khi sửa, `plan-reviewer` rà lại một lượt rồi mới băm.

### Câu 2 - D-T1..D-T5

| # | Hỏi | Đề xuất | Hệ quả nếu chọn khác |
|---|---|---|---|
| D-T1 | Có chia cho độ dao động s_a không | **Có**, theo cách sửa ở S-3/S-4 | Không chia: tài khoản thất thường chiếm nhãn dương (vẫn có ở độ nhạy 8) |
| D-T2 | Có tách tập giữ lại không | **Không**, và cấm chọn mô hình/đặc trưng trên bộ này | Tách: mất ~20 tài khoản, CI rộng thêm |
| D-T3 | Vai trò các giả thuyết | H1-acc chính; H1-smp, H2 phụ; thêm Δρ, MDE, 5 seed | |
| D-T4 | Biến kiểm soát | log(followers), log(thời lượng), log(tuổi bài) (bỏ ngày đăng vì N-1) | |
| D-T5 | Danh sách độ nhạy | Sửa theo N-2, N-3, N-4, N-13, thêm S-6 | |

### Câu 3 - Việc tay trước khi tính nhãn (không tốn API)

**(a) Ghi ID video ghim (~1-2 giờ).** TikTok cho ghim tối đa 3 video lên đầu trang cá nhân. Video ghim thường là video nổi nhất (được chọn **vì** đã nổi) và còn được xem thêm **vì** được ghim. yt-dlp không cho biết video nào được ghim. Nếu không ghi, các video này vào mẫu như video thường và làm nhãn dương lẫn hiệu ứng "được ghim". Cách làm: mở trang 131 tài khoản, xem 3 ô đầu lưới có biểu tượng ghim không, ghi ID. Sau đó loại chúng khỏi nhãn hoặc thêm độ nhạy.

**(b) Gán mù 60-100 video "dựng theo nhạc".** Biến M của H2 dựa vào Haiku. Độ tin cậy κ = 0,75 đo trên SMP; bộ mới đa ngôn ngữ, phong cách mới hơn, nên κ có thể khác. Gán mù (không xem nhãn Haiku) 60-100 video cho ra κ trên bộ mới. Câu này không cần bấm đúng thời điểm, gán trên iPhone được.

**Tôi đề xuất:** làm **(a)** vì rẻ và sửa một thiên lệch thật ở nhãn chính. **(b)** chỉ ảnh hưởng H2, vốn đã là phân tích phụ lực thấp: có thời gian thì làm 60 video, không thì ghi vào hạn chế.

### Câu 4 - Đường cong học trên SMP
Ý tưởng: huấn luyện SMP với 25%, 50%, 75%, 100% dữ liệu để xem thêm dữ liệu có làm AUC tăng không. Câu hỏi này không liên quan kế hoạch bộ tự thu, và đưa vào chỉ làm kế hoạch phình ra. **Đề xuất:** không đưa vào; nếu muốn thì ghi vào backlog SMP, gắn nhãn khám phá.

---

## 6. Thuật ngữ

| Từ | Nghĩa |
|---|---|
| AUC | Xác suất mô hình xếp một video "vượt" cao hơn một video "không vượt" chọn ngẫu nhiên. 0,5 = đoán mò, 1 = hoàn hảo |
| ΔAUC | AUC khi thêm đặc trưng nội dung trừ AUC khi chỉ có biến kiểm soát. Dương = nội dung có thêm thông tin |
| CI95% | Khoảng tin cậy 95%. Không chứa 0 = khác 0 có ý nghĩa thống kê |
| Bootstrap theo tài khoản | Rút ngẫu nhiên có hoàn lại **tài khoản** (cả cụm video) để ước lượng CI |
| GroupKFold | Chia dữ liệu thành 5 phần sao cho một tài khoản chỉ nằm ở một phần |
| MAD | Trung vị của độ lệch tuyệt đối khỏi trung vị; × 1,4826 thì tương đương độ lệch chuẩn nhưng ít bị giá trị cực đoan kéo |
| Spline | Đường cong trơn để mô tả quan hệ không thẳng (vd. thời lượng - lượt xem) |
| Phần dư | Giá trị thật trừ giá trị mô hình kỳ vọng; phần "hơn/kém kỳ vọng" |
| MDE | Hiệu ứng nhỏ nhất mà mẫu hiện có đủ lực phát hiện |
| κ (kappa) | Mức đồng thuận giữa hai người/máy gán nhãn, đã trừ phần trùng do may. ≥ 0,6 = khá |
| Độ nhạy | Chạy lại với một thay đổi để xem kết luận có bền không |
| Ghi trước / băm | Viết kế hoạch trước khi xem kết quả; sha256 + ngày chứng minh không sửa sau |
| Khám phá | Phân tích không ghi trước; chỉ gợi ý, không kết luận |
