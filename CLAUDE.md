# Short-Video Virality - bối cảnh cho Claude Code

Chủ dự án: Long. Gốc: `E:\Work\short-video-virality\`. **Trạng thái và việc tiếp: `PLAN.md` mục 7.** Thuật ngữ: `CONTEXT.md`. Quy trình sửa/chạy: `WORKFLOW.md`. Lịch sử cũ của file này: `docs/history/claude_md_log_2026-12.md`.
<!-- Mục 2, 4, 6, 7, 8, 10, 12 được agent và src/devcheck.py trỏ tới theo số: giữ nguyên số mục. -->

## 1. Mục tiêu
- Portfolio cá nhân, **phi thương mại**, khởi động lại từ luận văn thạc sĩ của Long.
- Câu hỏi: yếu tố nội dung nào (kiểu dựng, đồng bộ A-V, text) **tương quan** với việc video TikTok **vượt kỳ vọng** so với quy mô tài khoản. Luôn diễn giải là tương quan, không nhân quả. Giả thuyết H1-H3 và phân tích ghi trước: `PLAN.md` mục 1.

## 2. Quyết định đã chốt
| Hạng mục | Quyết định |
|---|---|
| "Viral" | Vượt `popularity` kỳ vọng so với quy mô tài khoản, không phải watch time. Chưa biết `popularity` đo gì (bài MVP: `log2(r/d)+1`, chưa có xác nhận) → **không** gọi là "lượt xem/ngày", không đổi ngược ra lượt xem |
| Dataset chính | SMP-Video 2025 (`smpchallenge/SMP-Video`, HF gated, đã được cấp). Chỉ **4.000 bài train có nhãn** (2022-01-01 đến 2023-08-31); 2.000 bài test không có nhãn |
| Dataset phụ | Bộ tự thu (`SVV_DATASET=tiktok_self`, xem `CONTEXT.md`), phân tích riêng, không trộn với SMP. INFORMS 2024 tạm gác. **Loại** SnapUGC (nhãn watch time, video ít dựng) |
| Nhãn chính | `popularity` ~ spline log(followers) + ngày đăng + log(thời lượng); phần dư chia độ phân tán theo followers → z; top 20% = vượt kỳ vọng. Hồi quy và ngưỡng **chỉ fit trên phần train của từng fold**. Luôn báo cáo thêm bản không dùng thời lượng. `src/labeling/expected_label.py`, `reports/p2_expected_label.md` |
| Nhãn share (C) | Tạm gác: SMP không có share/view |
| NLP | 3 lớp: metadata (caption/tag), ASR, OCR |
| Mô hình | LightGBM + SHAP gộp theo nhóm đặc trưng, ablation theo nhóm, split theo user |
| Dạng video | Là **biến điều tiết** ("ngữ pháp" A-V khác theo dạng video). Hai trục (hình thức 5 nhóm, ý định 4 nhóm) thay bảng 11 nhãn; H2 dùng biến riêng "dựng theo nhạc" (điểm M). Định nghĩa: `CONTEXT.md`; ánh xạ: `src/labeling/video_type_groups.py` |
| Gán tay | Long gán 150 video (1 người gán). Nhãn chi tiết giữ để tra lại. Số cắt dùng cho phân tích = số sau xem lại (`annotation/review_state.json`); cột `so_cat_15s_dau` là số đếm lần đầu. Ngưỡng bộ phát hiện cắt giữ nguyên |
| API trả phí | Mỗi lượt cần Long đồng ý riêng (model, số video, chi phí) và theo checklist C của `WORKFLOW.md` |

## 3. Gán nhãn tay
- Quy tắc gán ở **hai nơi, sửa cả hai**: `annotation/labeling_guide.md` và `app/annotate/guide.html`.
- Trang gán `app/annotate/` (server stdlib) chỉ nghe một địa chỉ mạng riêng (chi tiết vận hành: `CLAUDE.local.md`); bật bằng `app\annotate\start_annotate.bat` (tự backup CSV vào `annotation/backup/`); cổng tường lửa: `open_firewall_admin.ps1` (Admin). **Không** mở video SMP ra Internet bằng link công khai.
- Nhãn cần thời điểm chính xác (bấm theo lúc cắt) phải gán trên PC, không gán trên điện thoại.

## 4. Nhóm đặc trưng
| Nhóm | Nội dung | Ghi chú |
|---|---|---|
| Kiểm soát | followers, ngày đăng, thời lượng | Dùng cho nhãn. Không có ngày thu thập (SMP) và không có category. Bỏ `user_friend_count` (hằng 0), `user_heart_count` (trùng `user_likes_count`), `user_likes_count` (có giá trị âm) |
| Visual | tốc độ cắt, độ dài cảnh trung vị, chuyển động, độ sáng/tương phản, có mặt người | Không dùng color histogram |
| Audio | onset, RMS, tỷ lệ lời nói/nhạc, tempo **đa ứng viên** + `tempo_peak_ratio` | Không tin 1 giá trị tempo librosa |
| A-V sync | `beat_cut_R`, `beat_cut_lag_ms`, `onset_strength_at_cut`, `av_xcorr_*` (`src/extract/av_sync_features.py`) | < 3 cắt → NaN + cờ `has_cuts`, không gán 0 |
| Text meta | độ dài, hashtag/emoji/mention, ngôn ngữ, sentiment, embedding | `suggested_words` bị loại (nghi rò rỉ) |
| ASR / OCR | speech_ratio, words/min, embedding / has_text, diện tích chữ, embedding | Cấu hình model là hằng số trong code (`src/extract/common.py`, `src/extract/`), không chép vào đây |

## 5. Giai đoạn
P0 kiểm kê → P1 pilot 300 video → P2 trích xuất 4.000 video → P3 mô hình (H1-H3, tập giữ lại mở **một lần**) → P4 README/demo. Lộ trình chi tiết: `PLAN.md` mục 3.

## 6. Bài học bắt buộc (luận văn cũ và dự án này)
- tempo librosa suy biến (86% ~122,5-123 BPM) → đa ứng viên tempo + cờ độ tin cậy.
- color_histogram_mean hằng số → kiểm tra phương sai, bỏ đặc trưng gần hằng trước khi train.
- Bảng số liệu từng lệch dữ liệu thật → **mọi con số trong báo cáo sinh tự động** từ file kết quả.
- Từng có trích dẫn không tồn tại → xác minh DOI/link mọi tài liệu tham khảo.
- Duration liên quan mạnh với nhãn → luôn báo cáo có/không có duration.
- Followers không rõ ghi lúc nào, có thể tăng nhờ chính video viral → nêu trong hạn chế.
- Lỗi mới trong dự án: bảng mục 4 của `WORKFLOW.md`.

## 7. Ràng buộc license SMP-Video
- Chỉ dùng **nghiên cứu/phi thương mại**. Không dùng cho việc ở công ty.
- Không dùng để huấn luyện/tinh chỉnh model generative AI nền tảng.
- **Không commit** dữ liệu gốc, video, đặc trưng, nhãn hay model đã train (đều là Derivative Works).
- Repo công khai phải có `NOTICE` với câu: "This SMP Challenge dataset is licensed under the SMP Challenge Community License, Copyright © SMP Challenge. All Rights Reserved." và ghi "Powered by SMP Challenge" trong README và demo.
- Không dùng tên/logo SMP để quảng bá; trích dẫn bài báo SMP Challenge.

## 8. Môi trường và lệnh
- Windows 11, i5-14400F, RAM 32 GB, **RTX 4060 8 GB VRAM** → ASR/OCR/embedding chạy local trên CUDA; LightGBM/SHAP trên CPU.
- **Không chạy song song hai stage GPU** (tràn 8 GB): tuần tự, giải phóng model giữa các stage.
- faster-whisper trên Windows cần DLL cuBLAS/cuDNN CUDA 12: `src.check_env.add_cuda_dlls`.
- Chạy từ thư mục gốc: `$env:PYTHONUTF8=1; .venv\Scripts\python.exe -m <module>`. Chọn bộ dữ liệu bằng `SVV_DATASET=smp|tiktok_self` (mặc định `smp`, xem `src/extract/common.py`).
- Seed 42 cho mọi bước ngẫu nhiên. Sau mỗi lần sửa code: `python -m src.devcheck` (0 ERROR).
- Git có từ 2026-12-05 (email commit là địa chỉ noreply GitHub). Tài liệu ghi trước vẫn khoá bằng ngày + sha256 ghi vào `PLAN.md` mục 7, không dựa vào lịch sử git.

## 9. Thư mục
`data/` (gitignored) · `annotation/` · `src/{collect,extract,labeling,model,explain}` · `app/annotate/` · `reports/` (báo cáo sinh tự động) · `logs/` (log, `*.bak`) · `docs/history/`.

## 10. Quy ước
- Giao tiếp và tài liệu **tiếng Việt**; tên file/thư mục/code mới **tiếng Anh** (repo có thể công khai).
- Ngày YYYY-MM-DD; số có phân cách hàng nghìn; dùng "-", không dùng "—". <!-- devcheck: ok -->
- Gắn mức tin cậy (Low/Medium/High) cho nhận định quan trọng; nêu giả định khi thiếu dữ liệu.
- Mọi thay đổi theo `WORKFLOW.md` (đọc → kế hoạch → sửa → kiểm tra → chạy → ghi lại). Job dài: một lệnh, theo lô, resume được.
- Trạng thái ghi vào `PLAN.md` mục 7, không ghi vào file này.

## 11. Luận văn cũ (chỉ đọc)
- Đường dẫn và quy tắc truy cập thư mục luận văn cũ: `CLAUDE.local.md` (máy cá nhân, không công khai). Thư mục đó có **file của sinh viên khác - không đọc/không dùng**.
- Kết quả cũ (SnapUGC-mini, nhãn watch time, 10-fold): Multimodal LightGBM AUC 0,6713; ΔAUC so với Visual +0,011 [0,0018; 0,0202]. **Không so sánh trực tiếp**, chỉ là bối cảnh trong README.

## 12. Tham chiếu
- SMP Challenge 2025 Video Track, lời giải hạng 1 MVP (arXiv 2507.00950): đặc trưng người dùng chi phối → cần ablation "chỉ nội dung" và nhãn vượt kỳ vọng.
- INFORMS 2024 Data Challenge (arXiv 2501.01422, 2502.17038): tham chiếu cho nhãn share.
- SnapUGC (Li et al., ECCV 2024, arXiv 2410.00289): dataset luận văn cũ, chỉ trích dẫn bối cảnh.
- Tổng quan taxonomy: `reports/lit_short_video_taxonomy.md`.

## 13. Agents (`.claude/agents/`)
- `coordinator` - phiên chính (`claude --agent coordinator`), chia việc, tổng hợp, báo Long.
- `plan-reviewer` - rà kế hoạch trước khi Long duyệt (chỉ đọc).
- `critic` - phản biện thiết kế/kết quả/diễn giải (chỉ đọc).
- `research-advisor` - tài liệu, xác minh DOI, phương pháp.
- `statistician` - chạy kế hoạch phân tích đã duyệt.
- `data-ops` - job dài: thu thập, trích xuất GPU, lượt API.
- `repo-optimizer` - code, dọn kho, tài liệu, CLAUDE.md, memory.
- `report-writer` - README, báo cáo kết quả, demo.
- `security-auditor` - bí mật, license, quyền riêng tư trước khi công khai (chỉ đọc).
