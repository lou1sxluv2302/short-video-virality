# Hướng dẫn gán nhãn tay

File cần điền: `annotation/annotation_sheet.csv` (chỉ lưu trên máy, không commit). Mở bằng Excel và khi lưu giữ định dạng **CSV UTF-8**. Không sửa các cột `stt`, `pid`, `file`, `kiem_tra_cat`.

Để tránh thiên lệch, trong lúc gán nhãn **không xem** `popularity`, số followers hay đặc trưng tự động. Xem hết video và **bật tiếng**. Video dài hơn 60 giây thì xem ít nhất 60 giây đầu, rồi lướt phần còn lại.

## 1. Dạng video (mọi dòng)

Cột `dang_chinh`: chọn đúng **một** mã, theo phần chiếm nhiều thời lượng nhất hoặc mục đích chính của video.

| Mã | Dạng | Dấu hiệu chính |
|---|---|---|
| `montage` | Montage ghép cảnh theo nhạc | Ghép từ 3 cảnh khác nhau trở lên, nhạc là xương sống, không có lời dẫn chính; nội dung là không khí/chủ đề chung. Kiểm tra: đổi thứ tự cảnh mà ý nghĩa tương tự → montage |
| `dance` | Nhảy theo trend | Nhảy hoặc vũ đạo là nội dung chính |
| `talking` | Talking head, kể chuyện, dạy học | Lời nói hoặc lời dẫn truyền tải nội dung chính |
| `transform` | Biến đổi, before-after, reveal | Có trạng thái trước và sau rõ ràng |
| `skit` | Skit, POV, hài | Tình huống diễn có kịch bản |
| `asmr` | ASMR, satisfying | Trọng tâm là âm thanh hoặc thao tác gây thỏa mãn |
| `moment` | Khoảnh khắc thật | Một sự việc thật được quay lại, 1 cảnh liền hoặc rất ít cắt, không kịch bản (thú cưng, trẻ em, phản ứng thật, bất ngờ). Kiểm tra: không ai quay thì chuyện vẫn xảy ra → moment. Không dùng cho quy trình, sản phẩm, daily routine ghép cảnh |
| `lipsync` | Lip-sync, âm thanh trend | Nhép theo lời hoặc diễn theo âm thanh có sẵn |
| `showcase` | Giới thiệu sản phẩm, dịch vụ, địa điểm | Cho xem thứ đã hoàn thiện (sản phẩm, cửa hàng, nhà hàng, xe), thường kèm nhạc/chữ, không có lời dẫn chính |
| `process` | Quy trình, thao tác nghề | Cho xem các bước làm ra một thứ (nấu ăn, pha chế, làm mi, làm răng, sửa chữa), không có thuyết minh dẫn dắt |
| `other` | Khác | Không thuộc các dạng trên, ghi rõ ở `ghi_chu` |

Nếu phân vân:
- **`montage` hay `transform`:** nếu điểm nhấn là kết quả trước/sau, chọn `transform`.
- **`skit` hay `lipsync`:** nếu dùng lời thoại có sẵn để nhép, chọn `lipsync`.
- **`talking` hay `montage`:** nếu tắt tiếng lời dẫn mà mất nội dung chính, chọn `talking`.
- **`dance` hay `lipsync`:** nếu vũ đạo là chính, chọn `dance`.
- **`montage` nhưng không khớp beat:** vẫn chọn `montage`; việc có khớp beat hay không được ghi ở mục 2.
- **`montage` hay `moment`:** 1 sự việc, ít cắt → `moment`; từ 3 cảnh/khoảnh khắc khác nhau ghép theo nhạc (kể cả tổng hợp clip thú cưng) → `montage`.
- **`moment` hay `skit`:** nếu có dàn dựng, có kịch bản, chọn `skit`; nếu quay lại điều tự nhiên xảy ra, chọn `moment`.
- **`talking` hay `asmr`** (vd. nấu ăn): nếu có thuyết minh giải thích, chọn `talking`; nếu chỉ có tiếng thao tác, không lời, chọn `asmr`.
- **`showcase` hay `talking`:** nếu lời dẫn truyền tải nội dung chính, chọn `talking`; nếu chỉ có nhạc hoặc chữ, chọn `showcase`.
- **`showcase` hay `process`:** cho xem thứ đã hoàn thiện thì chọn `showcase`; cho xem các bước làm ra nó thì chọn `process`.
- **`process` hay `asmr`:** trọng tâm là cách làm, tay nghề thì chọn `process`; trọng tâm là âm thanh, cảm giác thoả mãn thì chọn `asmr`.
- **`process` hay `transform`:** điểm nhấn là kết quả trước-sau thì chọn `transform`.
- **`showcase` hay `montage`:** giới thiệu một sản phẩm, địa điểm cụ thể thì chọn `showcase`, kể cả khi dựng nhiều cảnh theo nhạc. Việc cắt theo beat vẫn được đo riêng ở mục 2.

*Thêm `showcase` và `process`, thu hẹp `moment`: 2026-12-02, sau 40 video đầu có 30% là `other`. Nhãn cũ của 40 video này được lưu trong `annotation/review_queue.json`.*

Bản hướng dẫn chi tiết cho người gán (có ví dụ và cách dùng trang) nằm ở `app/annotate/guide.html`, mở tại `/guide` trên trang gán nhãn. Khi đổi quy tắc, sửa cả hai file.

Các cột còn lại:
- `dang_phu`: một mã khác nếu video thật sự pha trộn hai dạng, không có thì để trống.
- `do_chac_chan`: `1` = đoán, `2` = khá chắc, `3` = chắc chắn.

## 2. Kiểm chứng cắt và beat (chỉ dòng có `x` ở cột `kiem_tra_cat`)

- `so_cat_15s_dau`: số lần cắt trong **15 giây đầu** (hoặc cả video nếu ngắn hơn). Nên xem ở tốc độ 0,25x-0,5x. Không có lần cắt nào thì ghi `0`, không để trống.
  - **Tính:** chuyển đột ngột sang cảnh hoặc góc máy khác, jump cut. Chuyển cảnh mờ dần hoặc có hiệu ứng tính là 1 lần.
  - **Không tính:** máy quay di chuyển hoặc zoom liên tục, flash, chữ hay sticker xuất hiện.
- `cat_theo_beat`: nghe ở tốc độ thường, xét cả video. Điền một trong các giá trị:
  - `co`: phần lớn lần cắt khớp beat rõ ràng
  - `mot_phan`: chỉ một số đoạn khớp
  - `khong`: không khớp
  - `na`: có ít hơn 3 lần cắt, hoặc không có nhạc/beat rõ. Video có 0-2 cắt luôn là `na`, không phải `khong`

## 3. Cách làm

1. Gán thử 20 dòng đầu. Nếu có dạng khó phân biệt, sửa hướng dẫn này rồi xem lại 20 dòng đó.
2. Gán các dòng còn lại, mỗi đợt khoảng 30-50 video để tránh mệt.
3. Sau ít nhất một tuần, gán lại 30 video mà không xem nhãn cũ. So hai lần để biết bạn gán có nhất quán không (Cohen's κ).

Nếu có trên 10% video là `other`, hoặc một dạng có dưới 5 video, cần xem lại bảng phân loại trước khi chốt.
