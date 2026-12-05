# Quy trình làm việc, tối ưu và rà soát (chốt 2026-12-03)

Áp dụng cho mọi thay đổi trong dự án: code, job dài, gọi API, thu thập dữ liệu, phân tích. Mục tiêu: **không lặp, không sót, không phải chạy lại vì thiếu chuẩn bị**. Mỗi quy tắc dưới đây đều xuất phát từ một lỗi đã thực sự xảy ra (bảng ở mục 4).

## 1. Sáu bước cho mọi thay đổi

| Bước | Làm gì | Xong khi |
|---|---|---|
| 1. Đọc | Đọc code hoặc tài liệu liên quan và trạng thái hiện tại (`status`, log, tiến trình nền đang chạy) | Biết rõ cái gì đang chạy và cái gì sẽ bị ảnh hưởng |
| 2. Kế hoạch | Việc nhỏ: nêu 1-2 câu. Việc tốn tiền, tốn nhiều giờ hoặc không đảo ngược được: viết file kế hoạch trong `reports/`, gồm mục "đã sửa trước" và "cần Long quyết" | Mọi quyết định đã chốt **trước** khi chạy |
| 3. Sửa | Sửa ít nhất có thể; sao lưu file quan trọng vào `logs/*.bak` trước khi sửa lớn | Thay đổi nằm trong phạm vi đã nêu |
| 4. Kiểm tra | `python -m src.devcheck`; chạy thử khô (`--dry-run` / `--preflight`) hoặc trên một mẫu nhỏ | Không có ERROR; kết quả thử khớp kỳ vọng |
| 5. Chạy | Một lệnh duy nhất cho mỗi loại việc, chạy lại được, có khoá chống chạy song song, có quy tắc dừng | Có log; `status` cho thấy không còn phần thiếu |
| 6. Ghi lại | Quyết định → bảng quyết định trong tài liệu thiết kế; trạng thái → `PLAN.md` mục 7; điều cần nhớ lâu → memory | Phiên sau đọc là làm tiếp được, không phải hỏi lại |

## 2. Checklist theo loại việc

### A. Sửa code
- [ ] Code có ký tự thoát (`\n`, `\\`, regex): sửa bằng **Edit tool**, không dùng `sed` hay heredoc (shell làm mất `\` hoặc biến `\n` thành xuống dòng thật).
- [ ] Đọc JSONL bằng `common.read_jsonl`, không dùng `splitlines()`.
- [ ] Mọi bước ngẫu nhiên có seed 42; thay đổi seed hoặc tầng phải giữ được kết quả rút cũ tái lập.
- [ ] Đổi hằng số của tiến trình đang chạy: tiến trình đã nạp giá trị cũ → dừng rồi chạy lại (an toàn vì mọi lệnh đều chạy tiếp được từ chỗ dở).
- [ ] Chạy `python -m src.devcheck` trước khi báo xong.

### B. Job dài (trích xuất, thu thập, huấn luyện)
- [ ] **Một lệnh duy nhất** cho mỗi loại job (vd. `tiktok_collect run`, `extract.run_all`). Không ghép chuỗi lệnh theo phase bằng tay.
- [ ] Chạy lại được: bỏ qua phần đã xong, chỉ làm phần thiếu; ghi kết quả theo lô.
- [ ] Có khoá: không bao giờ chạy hai tiến trình cùng loại song song.
- [ ] Có lệnh `status` để đối chiếu đã xong / đang chờ / lỗi.
- [ ] Có quy tắc dừng rõ ràng (vd. 2 lỗi liên tiếp = bị chặn → dừng hẳn).
- [ ] Không chạy song song hai stage cùng dùng GPU (8 GB VRAM).

### C. Gọi API trả phí
- [ ] Long đồng ý cho **đúng lượt đó** (model, số video, chi phí).
- [ ] Kế hoạch chạy **một lần**: gộp mọi trường cần vào một lời gọi, chốt prompt, chốt danh sách cuối cùng, chốt danh sách tài khoản (không thêm sau).
- [ ] Preflight trên **mọi** mục: đủ đầu vào, không còn mục thiếu ngữ cảnh.
- [ ] Lô đầu (khoảng 20) là một phần của chính lượt chạy → kiểm tra → chạy tiếp trong cùng file.
- [ ] Chỉ chạy lại mục lỗi kỹ thuật, tối đa 2 lần; không sửa prompt giữa chừng.
- [ ] Kết quả của từng bộ dữ liệu ghi vào file riêng.

### D. Thu thập dữ liệu
- [ ] Không chọn video theo kết quả (viral); mẫu đã rút không bao giờ rút lại.
- [ ] Đổi khung hoặc quy tắc giữa chừng: dừng → sửa → ghi quyết định kèm hệ quả → chạy tiếp. Phần đã rút giữ nguyên, gắn tầng.
- [ ] Không proxy, VPN, giải captcha hay đăng nhập; bị chặn thì dừng và ghi lại.
- [ ] Không đưa dữ liệu, video hay đặc trưng lên git (license).

### E. Phân tích và báo cáo
- [ ] Ghi trước kế hoạch phân tích (giả thuyết, thước đo, tiêu chí "đạt"), rồi mới xem quan hệ đặc trưng - nhãn.
- [ ] Mọi con số trong báo cáo do script sinh từ file kết quả, không gõ tay.
- [ ] Gắn mức tin cậy (Low/Medium/High); diễn giải theo hướng tương quan.
- [ ] Phân tích độ nhạy đã cam kết (vd. chỉ s1, bỏ pilot, bỏ kênh vào qua hashtag, bỏ kênh nghi đăng lại).

## 3. Rà soát định kỳ (tối ưu)

| Khi nào | Làm gì |
|---|---|
| Sau mỗi thay đổi code | `python -m src.devcheck` |
| Trước mỗi job dài hoặc lượt API | Rà kế hoạch theo checklist B/C; ghi mục "rà soát" vào file kế hoạch |
| Cuối mỗi giai đoạn (vd. thu thập xong, trích xuất xong) | Rà code giai đoạn đó: trùng lặp, đường chết, hằng số rải rác → gom lại (`/simplify`); dọn file tạm (skill dọn kho); cập nhật `PLAN.md` |
| Khi gặp lỗi mới | Sửa lỗi + thêm một quy tắc vào `src/devcheck.py` (nếu bắt tự động được) + một dòng vào bảng mục 4 |

## 4. Bài học → quy tắc → cách kiểm tra

| Lỗi đã gặp | Quy tắc | Kiểm tra |
|---|---|---|
| `splitlines()` tách dòng ở U+2028 trong caption → vỡ JSON (2026-12-03) | Đọc JSONL bằng `read_jsonl` | devcheck (ERROR) |
| `sed` biến `\n` thành xuống dòng thật trong code (2026-12-03, 2 lần) | Sửa ký tự thoát bằng Edit tool | devcheck (ERROR khi không compile hoặc chuỗi bị cắt) |
| Ba chuỗi lệnh tải chạy song song, chồng request (2026-12-03) | Một lệnh `run` + khoá `.run.lock` | Khoá từ chối tiến trình thứ hai |
| Lượt API có thể ghi lẫn kết quả SMP và bộ tự thu | Tên file kết quả theo bộ dữ liệu | Preflight in đường dẫn |
| Rút mẫu từ danh sách liệt kê dở có thể lệch mẫu vĩnh viễn | Chỉ rút khi `.done` khớp khung hiện tại | Log "list not complete … skipped" |
| tempo librosa suy biến, color histogram hằng số (luận văn cũ) | Tempo đa ứng viên; bỏ đặc trưng gần hằng | Kiểm tra phương sai trước khi train |
| Bảng số liệu không khớp dữ liệu, trích dẫn không tồn tại (luận văn cũ) | Số liệu sinh tự động; xác minh DOI/link | Script báo cáo; `refs_verified.md` |
| Haiku chạy nhiều lượt v1-v6 (2026-12-02) | Lượt API theo checklist C | File kế hoạch có mục rà soát |
| CLAUDE.md ghi ASR "small, int8" trong khi code dùng `large-v3-turbo` float16; README còn ghi "đang ở P0" (phát hiện 2026-12-04) | Tài liệu trỏ tới hằng số trong code, không chép lại; trạng thái chỉ ghi ở `PLAN.md` mục 7 | Rà soát cuối giai đoạn (mục 3) |
| 4 bài ảnh TikTok lưu dạng `.mp4` chỉ có audio làm stage visual lỗi `IndexError` (2026-12-04) | Nhận bài ảnh theo `vcodec == "none"` trong info.json, không chỉ theo đuôi file | `load_posts()`: không còn dòng `vcodec == "none"` mà `is_photo_post` sai |
| Code công khai (`vlm_classify`) import hằng số từ `src/collect/` - thư mục không công khai (phát hiện 2026-12-04) | Hằng số dùng chung đặt ở `src/extract/common.py`; `src/collect/` chỉ import từ code công khai, không ngược lại | devcheck (ERROR khi import `src.collect` ngoài `src/collect/`) |
| Báo cáo công khai có thể nêu tên tài khoản TikTok tự thu (quyết định A1, 2026-12-04) | Báo cáo nêu tài khoản phải nằm trong `.gitignore` | devcheck (WARN, chỉ in tên file và số lần) |
