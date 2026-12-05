# Nhật ký CLAUDE.md đến 2026-12-04

Phần lịch sử/trạng thái tách khỏi `CLAUDE.md` ngày 2026-12-04 (bản gốc đầy đủ: `logs/CLAUDE.md.bak`). Chép nguyên văn, không sửa số liệu. Trạng thái hiện tại: `PLAN.md` mục 7. Đây là bản ghi lịch sử - không cập nhật tiếp.

Gồm: mục 3 (taxonomy nháp và lịch sử gộp nhóm), mục 5 (kế hoạch P0-P4 ban đầu), mục 9 (cây thư mục ban đầu), mục 12 (tham chiếu và thử nghiệm 1 video), mục 13 (nhật ký P0-P2).

## 3. Bảng dạng video (taxonomy nháp - chốt sau khi gán tay)
montage cắt theo beat · nhảy theo trend · talking head/kể chuyện/dạy học · biến đổi/before-after/reveal · skit/POV/hài · ASMR/satisfying · khoảnh khắc thật (thú cưng, trẻ em, bất ngờ) · lip-sync/âm thanh trend · **showcase** (giới thiệu sản phẩm/dịch vụ/địa điểm) · **process** (quy trình, thao tác nghề) · khác

2026-12-02: thêm showcase + process và thu hẹp moment, vì 40 video đầu có 30% là `other` (nhiều tài khoản doanh nghiệp: nha khoa, bán hàng, HR). Chỉ 2/40 là montage → giả thuyết beat-cut trong nhóm montage có thể thiếu mẫu; chờ đủ 150 video rồi đánh giá lại. Quy tắc chi tiết ở `annotation/labeling_guide.md` và `app/annotate/guide.html` (sửa cả hai khi đổi).

**Gộp nhóm (chốt 2026-12-02):** khi gán vẫn giữ nhãn chi tiết; gộp ở bước phân tích bằng bảng ánh xạ. Dự kiến: dance + skit + lipsync → "trình diễn"; nhóm < ~8 video/150 gộp vào nhóm gần nhất; **montage giữ riêng** dù ít (nhóm của giả thuyết chính, bù mẫu bằng nhãn tự động trên 6.000 video). Quyết định cuối sau khi đủ 150 video. **Đã chốt 2026-12-02** trong `src/labeling/video_type_groups.py`: showcase · talking · process (+asmr) · moment · transform · performance (dance+skit+lipsync) · montage · other.

**Thay thế 2026-12-02 (sau grill kế hoạch):** hai trục - hình thức 5 nhóm (nói · thao tác · trình diễn · dựng nhạc = montage+transform · ghi lại/khác) và ý định 4 nhóm (quảng bá · thông tin · giải trí · cá nhân). Kế hoạch tổng quát, giả thuyết H1-H3, phân tích chính H2 ghi trước: `PLAN.md`. Thuật ngữ: `CONTEXT.md`.

## 5. Kế hoạch theo giai đoạn
- **P0 - Setup & kiểm kê**: venv, `hf auth login`, liệt kê file repo SMP-Video, tải metadata (chưa tải video), báo cáo schema: trường nào có (views, shares, followers, thời gian đăng, caption, tag), tỷ lệ thiếu, phân phối nhãn. Kiểm tra GPU bằng `nvidia-smi`.
- **P1 - Pilot 300-500 video**: chạy toàn bộ extractor, đo thời gian/video, tỷ lệ video có lời nói/chữ/≥3 cắt, phân phối `beat_cut_R`. Long gán tay 100-200 video.
- **P2 - Trích xuất toàn bộ**: chạy theo lô, checkpoint ra parquet, log lỗi từng video, chạy lại được khi gián đoạn.
- **P3 - Mô hình & giải thích**: split theo **user** (tránh rò rỉ), 5/10-fold, kiểm tra thêm trên các bài train mới nhất (loại user trùng giữa hai phần), nhãn B fit trong từng fold, scaler/encoder nằm trong Pipeline, ablation theo nhóm, bootstrap CI cho ΔAUC, SHAP gộp nhóm, phân tích theo dạng video.
- **P4 - Demo & README**: Streamlit demo (dùng video tự tạo làm ví dụ), README + NOTICE.

## 9. Cấu trúc thư mục
```
E:\Work\short-video-virality\
├─ CLAUDE.md  README.md  NOTICE  .gitignore  requirements.txt
├─ data\            (gitignored)
│  ├─ raw\          dữ liệu gốc SMP-Video
│  ├─ interim\      audio wav, frame mẫu, transcript, OCR thô
│  ├─ features\     parquet đặc trưng theo nhóm
│  └─ labels\       nhãn B/C đã tính
├─ annotation\      nhãn tay dạng video + hướng dẫn gán nhãn
├─ src\
│  ├─ extract\      visual.py audio.py av_sync_features.py text_meta.py asr.py ocr.py
│  ├─ labeling\     tạo nhãn vượt kỳ vọng, phân loại dạng video
│  ├─ model\        train, CV, ablation
│  └─ explain\      SHAP, PDP, phân tích theo dạng video
├─ notebooks\       khám phá, kiểm kê
├─ app\             Streamlit demo
├─ reports\figures\
└─ logs\
```

## 12. Tham chiếu & phát hiện ban đầu
- **SMP Challenge 2025 Video Track**: lời giải hạng 1 (MVP, arXiv 2507.00950) dùng đặc trưng video sâu + **đặc trưng người dùng** (followers, tổng like, số video...) + CatBoost. → Kỳ vọng đặc trưng người dùng chi phối; dự án này cần ablation "chỉ nội dung" và nhãn B để tách phần nội dung.
- **INFORMS 2024 Data Challenge** (TikTok, views/likes/comments/shares; arXiv 2501.01422, 2502.17038) - nguồn tham chiếu cho nhãn share.
- **SnapUGC** (Li et al., ECCV 2024, arXiv 2410.00289) - dataset của luận văn cũ, chỉ trích dẫn làm bối cảnh.
- **Thử nghiệm A-V sync trên 1 video mẫu** (TikTok, 10 s, 2026-12-01): librosa mặc định cho 136 BPM → không thấy khớp; ứng viên 89 BPM → 7 cắt khoá pha R = 0,80 (Rayleigh p = 0,007), cắt **sớm hơn beat ~130-170 ms**, ~1 cắt/beat. Bài học: dùng đa ứng viên tempo và đo khoá pha thay vì cửa sổ ±100 ms. Chỉ là 1 video (n = 7 cắt) - không khái quát hoá.
- Giả thuyết cần kiểm định (chưa phải kết luận): video cắt theo beat có xu hướng lan truyền hơn - **trong nhóm montage**, sau khi kiểm soát thời lượng và tốc độ cắt.

## 13. Việc tiếp theo ngay

**Trạng thái mới nhất và việc làm tiếp: `PLAN.md` mục 7 (ticket).** Cuối 2026-12-02: P2 xong; Haiku v3 gán hai trục cho 4.000 video; Long gán xong "dựng theo nhạc" 150 video (κ Haiku 0,72, Sonnet 0,79, quy tắc đặc trưng 0,79). 2026-12-03: D1-D5 đã quyết, Bước 2 xong; Bước 3: H1 đạt (ΔAUC +0,156), H2 không phát hiện; còn H3 và mở tập giữ lại. **Tạm dừng phân tích SMP từ 2026-12-03 để bổ sung dữ liệu gần đây** (xem đầu PLAN mục 7). Mọi lần gọi API trả phí cần Long đồng ý. Phần dưới là lịch sử.
**P0 xong** 2026-12-01: `reports/p0_inventory.md`, `reports/p0_environment.md`, `reports/p0_benchmark.md`.

**P1: trích xuất tự động xong** 2026-12-01 (300/300 video, 0 lỗi): `reports/p1_pilot.md`. Không còn tác vụ nền. **Phần gán tay chưa làm.** Chạy lệnh từ thư mục gốc bằng `.venv\Scripts\python.exe`, đặt `PYTHONUTF8=1`.
1. Long xem báo cáo P1 và bảng dạng video trong `annotation/labeling_guide.md`.
2. Long gán tay `annotation/annotation_sheet.csv` (150 video, 40 video đếm cắt) qua trang `app/annotate/` (chốt 2026-12-02): server stdlib chỉ nghe IP Tailscale của máy (cổng 8501), Long gán từ điện thoại qua Tailscale. Bật bằng `app\annotate\start_annotate.bat`; cổng tường lửa mở một lần bằng `open_firewall_admin.ps1` (cần Admin). Mỗi lần bật server tự backup CSV vào `annotation/backup/`. Không mở video SMP ra Internet bằng link công khai.
   - 2026-12-02: xong 40/150 (#1-#40, đủ phần đếm cắt). Kiểm chứng cắt: `reports/p1_cut_validation.md` (`-m src.labeling.validate_cuts`): trung vị lệch 1 cắt, ρ 0,68, κ(≥3 cắt) 0,64; đổi ngưỡng không cải thiện, sai số dồn vào 12 video (nghi jump cut bị bỏ sót / nhấp nháy đều ~1 s bị đếm thừa).
   - Đã tự đổi beat `khong`→`na` cho 7 video ≤ 15 s có < 3 cắt (log ở `logs/annotate_server.log`).
   - Xem lại xong 2026-12-02 (`/review`, hàng đợi `annotation/review_queue.json`, kết quả `annotation/review_state.json`): 19 dạng, 17 beat, 12 cắt. **Máy đúng, đếm tay lần đầu sai** (đa số do đếm quá 15 s): precision 0,97, recall 1,00 trên 12 video lệch nhiều; sau xem lại MAE 0,50, ρ 0,91, κ 0,95 (lạc quan vì thiên lệch neo). Bộ phát hiện cắt giữ nguyên ngưỡng. Số cắt dùng cho phân tích = số sau xem lại (review_state), cột `so_cat_15s_dau` giữ số lần đầu.
   - #13, #21 beat → `na` (1 cắt). **Vòng 2 đếm mù**: 20 video `kiem_tra_cat = "x2"` trong #41-#150 (`-m src.labeling.add_blind_cut_round`, phân tầng 10/10 theo số cắt máy, seed 42), "+1" khoá sau 15 s, thời điểm bấm lưu ở `review_state.json` → `blind`. `validate_cuts` mục 7 = ước lượng chính (precision/recall theo thời điểm). Long đang gán tiếp #41-#150.
   - 2026-12-02: xong 91/150. 7 video x2 (#46, 48, 51, 55, 58, 62, 84) bị bấm "+1" khi video dừng (mọi lần bấm cùng thời điểm) → Long gán trên điện thoại nên **không bấm đúng lúc được, chỉ đưa tổng số** → vòng 2 chỉ so **số lượng** (đã khôi phục số đếm của 7 video; thời điểm bấm giữ trong `first_attempt` nhưng không dùng). Precision/recall mù theo thời điểm chưa có - nếu cần, phải đánh dấu trên PC.
   - **Gán tay xong 150/150 (2026-12-02).** Phân bố: showcase 38, talking 32, process 25, moment 17, transform 11, montage 8, other 7, dance 4, skit 4, asmr 2, lipsync 2; chắc chắn 1/2/3 = 17/91/42. Vòng 2 đếm mù (20 video, chỉ số lượng): MAE 1,10, bias +0,10, ρ 0,81, κ(≥3 cắt) 0,70. moment tăng từ 4 (#1-#91) lên 17 (cả 150) sau khi làm rõ định nghĩa → cần xem có trôi nhãn không khi gán lại.
   - **P2 xong** 2026-12-02 15:11-18:58 (`-m src.extract.run_all --all`, log `logs/p2_run.log`): 4.000 video, chỉ 1 lỗi (1 bài file hỏng, thiếu visual/av_sync).
   - Phân loại dạng tự động (`-m src.labeling.classify_video_type`, báo cáo `reports/p1_video_type_auto.md`): CLIP zero-shot B32/L14, có học (CLIP + bảng + text embedding) đều chỉ **κ ≈ 0,20-0,33** so với nhãn tay (8 nhóm) → chưa đủ dùng. Hay nhầm showcase/process/moment (khác nhau ở ý định, không thấy qua 8 frame). Hướng tiếp: VLM local sau P2, hoặc biến điều tiết dựa trên đặc trưng (vd. "dựng theo nhạc").
   - VLM (`-m src.labeling.vlm_classify run/evaluate`, kết quả `data/labels/vlm/*.jsonl`, báo cáo `reports/p1_video_type_vlm.md`): cùng prompt (định nghĩa + quy tắc phân vân + 11 câu có/không) cho Qwen3-VL local và Claude API; chấm cả nhãn trực tiếp và nhãn suy từ quy tắc. Qwen3-VL-2B ~9-13 s/video. Đã cài `anthropic`, `accelerate`, `bitsandbytes`. **Claude backend chưa chạy thật**: cần Long cài key ở PC (không dán key vào chat) và chốt chuyện license (gửi frame/transcript SMP ra API). Kết quả (2026-12-02): Qwen 2B v1/v2 κ nhóm 0,31; Qwen 4B 4-bit v2 κ 0,26 (trực tiếp) / 0,30 (theo quy tắc) → **VLM local không hơn CLIP (0,33)**. Lỗi chính: showcase bị gán thành talking/transform/montage; moment recall 0,12.
   - Việc tiếp: chốt gộp nhóm (xong); phân loại tự động (CLIP/VLM) + κ; gán lại 30 video sau ≥ 1 tuần (từ 2026-12-09) để đo độ nhất quán; xin Long đồng ý chạy P2.
   - Phân bố 40 video sau sửa: talking 13, showcase 7, process 6, other 5, transform 4, montage 2, asmr 2, moment 1.
3. Sau khi có nhãn tay: kiểm chứng phát hiện cắt, phân loại dạng video bằng CLIP/VLM (Cohen's κ).
4. **Chưa chạy P2** (`-m src.extract.run_all --all`) khi Long chưa đồng ý. Nên kiểm chứng phát hiện cắt trước, vì mọi đặc trưng `beat_cut_*` phụ thuộc vào bước này.
5. Hỏi ban tổ chức SMP về định nghĩa `popularity` (r là gì, d tính thế nào) trước khi viết báo cáo.
