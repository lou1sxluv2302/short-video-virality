# Rà lại kế hoạch bộ tự thu trước khi khoá (2026-12-05)

Người rà: `plan-reviewer` (chỉ đọc). Ghi chú chi tiết: `.claude/agent-memory/plan-reviewer/tiktok-self-review-facts.md`. Không ghi tên tài khoản. Agent không ghi được vào `reports/` nên phiên chính lưu file này và ghi cột "Đã xử lý".

**Phạm vi kiểm tra.** Không đọc lượt xem cùng đặc trưng, nhãn Haiku hay biến kiểm soát; không tính R-acc. Có chạy `acc_label check`, đọc cấu trúc file fold, và đếm lượt xem rỗng/bằng 0 cùng đơn vị làm tròn.

**Kết luận.** S-1..S-6 và N-1..N-14 đã có trong văn bản. Còn 4 việc phải sửa trước khi khoá, đều nhỏ.

## A. Phải sửa trước khi khoá

| # | Vấn đề | Đã xử lý |
|---|---|---|
| A1 | Code chưa bỏ video ghim khỏi mẫu. `MIN_REF` không được dùng. Tài khoản không có bài tham chiếu bị mất khỏi kết quả mà không báo | Phần bỏ video ghim đã gỡ hẳn sau khi Long quyết không xử lý video ghim (2026-12-05); `account_deviation` loại tài khoản < 12 bài, trả danh sách trong `attrs["excluded"]` |
| A2 | T1 ("một tài khoản > 10% nhãn dương") không thể xảy ra: tối đa 33/562 ≈ 5,9%. T2 chưa rõ ngũ phân vị chia theo gì, giá trị trùng xử lý ra sao | T1 = 12 tài khoản nhiều dương nhất chiếm > 40%; T2 chia ngũ phân vị theo tài khoản, `rank(method="first")`. Code: `label_triggers` |
| A3 | Độ nhạy theo tập con chưa nói cách tính lại nhãn: d, labeler, cột fold | Mục 6 kế hoạch: d giữ nguyên (tập tham chiếu đầy đủ), labeler và ngưỡng fit lại trên tập con trong từng fold, giữ `fold_s42` |
| A4 | Nhãn hàng train, độ nhạy 10c và cách bỏ NaN ở 10d chưa có trong code được băm | `fold_labels` (train/test theo fold), `within_account_top` (10c), bỏ d = NaN trước khi fit |

## B. Nên sửa

| # | Vấn đề | Đã xử lý |
|---|---|---|
| B1 | Chú thích trong code lệch số thứ tự độ nhạy; ghi "16" tài khoản < 31 bài (đúng là 15) | Sửa |
| B2 | Mẫu số của số bài thiếu `duration`: đúng là 43 / 32.620 bài tham chiếu của 117 tài khoản | Sửa (kế hoạch, docstring; `check` in số này) |
| B3 | MDE: SE ≈ 0,023-0,027 → MDE ≈ 0,06-0,08 | Sửa |
| B4 | Quy tắc bền "giảm > 50%" vô nghĩa khi ước lượng chính ≤ 0 | Chỉ áp dụng khi ước lượng chính > 0; nếu ≤ 0 thì chỉ xét đổi dấu |
| B5 | 10c không đổi z_acc, nên không áp dụng cho H2 | Ghi "không áp dụng cho H2" |
| B6 | Tập hài hoà chưa có khoảng followers | Phần giao giữa [phân vị 5%; 95%] của log10(followers+1) ở hai bộ |
| B7 | Phiên bản thư viện; quyết định việc tay (b) | Ghi phiên bản vào mục 8. Quyết định (a), (b): không làm, ghi ở mục 9 kế hoạch |

## C. Đã ổn
- **S-1:** đã có thước đo giữa / trong / trung bình theo tài khoản.
  - Thước đo chính cho "trong tài khoản" là ΔAUC trung bình theo tài khoản, thay cho thành phần trong gộp. Thay đổi này chấp nhận được.
- **Code S-2..S-4 khớp văn bản:**
  - spline 3 nút theo phân vị, bậc 3, ngoại suy tuyến tính;
  - không có mô hình độ phân tán;
  - s_a tính bằng MAD sau khi trừ mức thường cục bộ, có sàn 0,10;
  - cửa sổ căn giữa không lệch một;
  - khoảng rút cho độ nhạy làm tròn là [v - u/2; v + u).
- **S-5:** phương án 10c chấp nhận được. Hai phương án cũ không chữa được T1/T2.
- **S-6:** dùng cả họ hashtag là hợp lý, khớp 54 video / 20 tài khoản.
- **N-13:** tập tham chiếu chỉ gồm video là không làm được. Chấp nhận: danh sách liệt kê không có trường nào phân biệt bài ảnh.
- **Mọi con số đã đối chiếu và khớp:** mẫu, đường vào, tập tham chiếu, các tập con độ nhạy (gồm 10c 2.811 / 116 và 10d bỏ 9 video).
- **File fold:** sha256 khớp và tạo lại cho file giống hệt. Ở cả 5 seed, mỗi tài khoản chỉ nằm trong một fold.
- **Lượt xem:** không có giá trị rỗng hay bằng 0. Đơn vị làm tròn đúng cả với ≥ 10M.
- **Không thấy rò rỉ.**
