# Short-Video Virality

Nghiên cứu tương quan giữa đặc điểm nội dung video TikTok (SMP-Video 2025 và bộ tự thu) và mức lan truyền vượt kỳ vọng so với quy mô tài khoản.

## Biến mục tiêu

**Popularity**:
Điểm phổ biến do SMP-Video cung cấp cho mỗi bài; chưa xác minh nó đo gì.
_Avoid_: lượt xem, lượt xem/ngày, views

**Phần dư kỳ vọng**:
Chênh lệch giữa popularity thực tế và popularity dự kiến theo các biến kiểm soát, **chia cho độ phân tán dự kiến** ở cùng quy mô tài khoản (z, từ 2026-12-03), fit trong phần train của từng fold. Kỳ vọng: spline của log(followers) + ngày đăng + log(thời lượng); độ phân tán: |phần dư| theo cùng spline. Là biến mục tiêu liên tục, dùng cho kiểm định H2. Code: `src/labeling/expected_label.py`.
_Avoid_: residual popularity, điểm viral

**Vượt kỳ vọng**:
Bài có phần dư kỳ vọng thuộc top 20% (ngưỡng fit trong phần train của từng fold). Là biến mục tiêu nhị phân, dùng cho H1, H3 và trình bày.
_Avoid_: viral (khi không nói rõ), nhãn B, lan truyền

**Bộ tự thu**:
Dữ liệu TikTok Long thu bằng yt-dlp ngày 2026-12-03/04: 117 tài khoản, 2.812 video phân tích, đăng 2025-05 đến 2026-10, có lượt xem thật. Mã bài `TT<id>`; chạy pipeline với `SVV_DATASET=tiktok_self`. Phân tích riêng, không trộn với SMP.
_Avoid_: dữ liệu mới (khi không nói bộ nào), C26

**Tầng thời gian**:
s1 = video đăng 2026-07 đến 2026-10 (rút trước), s0 = 2025-05 đến 2026-06 (rút sau khi mở rộng cửa sổ). Chỉ có ở bộ tự thu.

**R-acc**:
Nhãn chính của bộ tự thu: log lượt xem so với trung vị cục bộ (±15 bài lân cận theo thời gian, bỏ chính bài) của chính tài khoản, chỉnh theo thời lượng và tuổi bài, top 20% trong fold. Định nghĩa đầy đủ: `reports/analysis_plan_tiktok_self.md` mục 3.1.
_Avoid_: viral, vượt kỳ vọng (khi không nói nhãn nào)

**R-smp**:
Nhãn của bộ tự thu tính giống cách SMP (spline log followers + ngày đăng + log thời lượng, thêm log tuổi bài) nhưng trên log lượt xem; chỉ để so với SMP.
_Avoid_: popularity (bộ tự thu không có popularity)

**Biến kiểm soát**:
Followers (log), ngày đăng, thời lượng - các yếu tố quy mô/bối cảnh dùng để tính popularity dự kiến.
_Avoid_: baseline features, user features

## Dạng video

**Nhãn chi tiết**:
Một trong 11 nhãn gán tay (montage, dance, talking, transform, skit, asmr, moment, lipsync, showcase, process, other); chỉ dùng để tra lại, không dùng trực tiếp trong phân tích.

**Trục hình thức**:
Cách video được quay và dựng, nhìn thấy được trên màn hình; 5 nhóm: nói, thao tác, trình diễn, dựng nhạc, ghi lại/khác. Là biến điều tiết.
_Avoid_: thể loại, genre, dạng video (khi không nói trục nào)

**Trục ý định**:
Mục đích giao tiếp của video; 4 nhóm: quảng bá, thông tin, giải trí, cá nhân. Chỉ dùng cho phân tích khám phá.
_Avoid_: showcase (như một dạng hình thức)

**Nhóm dựng nhạc**:
Một nhóm của trục hình thức (montage + transform); chỉ dùng cho H3.
_Avoid_: montage (khi nói về cả nhóm); dùng thay cho "dựng theo nhạc"

**Dựng theo nhạc**:
Thuộc tính có/không, độc lập với nội dung: video ghép từ ≥ 3 cảnh hoặc ảnh và nhạc là nền chính, không có lời nói dẫn dắt; không đòi cắt đúng beat. Trending sound có giọng nói dùng làm nền tính là nhạc; chỉ lời của người làm video giải thích cảnh đang chiếu mới là thuyết minh. Là biến điều tiết của H2, dạng điểm M từ 0 đến 1.
_Avoid_: montage, nhóm dựng nhạc, music edit (khi nói về biến của H2)

## Phân tích

**Baseline phần dư kiểm soát**:
Mô hình chỉ dùng biến kiểm soát để dự đoán vượt kỳ vọng; đo phần phi tuyến mà hồi quy tạo nhãn bỏ sót. Mốc so sánh cho ΔAUC của H1.
_Avoid_: baseline, mô hình kiểm soát

**Ý nghĩa thực tế (H1)**:
ΔAUC so với baseline phần dư kiểm soát có CI95% không chứa 0 và ≥ 0,01; dương nhưng < 0,01 gọi là tín hiệu yếu.
_Avoid_: có ý nghĩa (khi chỉ dựa vào p-value)

**Phân tích chính**:
Một phân tích được ghi trước khi xem kết quả, là căn cứ duy nhất để kết luận về H2. Mọi phân tích khác là phân tích khám phá.
_Avoid_: kết quả chính (khi chọn sau)

**Tập giữ lại**:
Khoảng 15% bài mới nhất theo ngày đăng, loại user trùng, chỉ mở một lần sau khi chốt mô hình.
_Avoid_: test set (dễ nhầm với test của SMP, không có nhãn)
