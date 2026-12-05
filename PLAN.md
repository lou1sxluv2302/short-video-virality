# Kế hoạch tổng quát - Short-Video Virality

Cập nhật: 2026-12-02 (sau buổi grill kế hoạch); bảng mục 2 và mục 7 cập nhật 2026-12-04. File này là "la bàn" của dự án: mỗi việc mới phải trả lời được **nó phục vụ giả thuyết nào ở mục 1**. Thuật ngữ ở `CONTEXT.md`; chi tiết kỹ thuật và ràng buộc ở `CLAUDE.md`.

## 1. Đích đến

**Câu hỏi chính:** yếu tố nội dung nào (kiểu dựng, đồng bộ âm thanh-hình ảnh, chữ/lời nói) **tương quan** với việc một video TikTok **vượt kỳ vọng** so với quy mô tài khoản?

| # | Giả thuyết | Biến mục tiêu | Loại | Tiêu chí trả lời |
|---|---|---|---|---|
| H1 | Đặc trưng nội dung có thêm tín hiệu ngoài biến kiểm soát | Vượt kỳ vọng (nhị phân) | Xác nhận | ΔAUC (toàn bộ nội dung so với baseline phần dư kiểm soát): CI95% không chứa 0 **và** ≥ 0,01 = có ý nghĩa thực tế; dương nhưng < 0,01 = tín hiệu yếu |
| H2 (chính) | Trong **nhóm dựng nhạc**, cắt khớp beat tương quan với phần dư kỳ vọng | Phần dư kỳ vọng chuẩn hoá z (liên tục, định nghĩa ở Bước 2) | Xác nhận, **phân tích chính ghi trước** (mục 1.1) | CI95% của hệ số/ρ không chứa 0. Nếu rỗng: báo cáo "không phát hiện tương quan \|ρ\| ≥ 0,12" (lực 80% với n ~590), **không** nới định nghĩa để chạy lại |
| H3 | Tầm quan trọng của nhóm đặc trưng khác nhau theo dạng hình thức (và ý định) | Vượt kỳ vọng (nhị phân) | **Khám phá**, hiệu chỉnh FDR | Mô tả, không kết luận xác nhận |

### 1.1. Phân tích chính của H2 (ghi trước, sửa lần cuối 2026-12-02 trước khi xem bất kỳ kết quả H2 nào; không đổi sau khi xem kết quả)
Biến điều tiết của H2 **không** lấy từ trục hình thức 5 nhóm (quyết định 2026-12-02 sau khi tìm nguyên nhân κ thấp: nhãn chọn-một-nhóm trộn nội dung với cách dựng; quy tắc cũ "showcase thắng montage" đẩy video quảng cáo dựng theo nhạc ra khỏi nhóm). Thay bằng câu hỏi riêng **dựng theo nhạc** (có/không, định nghĩa ở `CONTEXT.md`).
- Biến mục tiêu: z (phần dư kỳ vọng chuẩn hoá, `ExpectedLabeler.residual`, fit trong fold train; đổi từ phần dư thô sang z ngày 2026-12-03 - D4, trước khi xem kết quả H2).
- Mẫu: **mọi** video có `has_cuts = True` (≥ 3 cắt), thuộc tập phát triển (`split = dev`). Không cắt mẫu theo nhóm.
- Điểm dựng theo nhạc **M = (H + R) / 2** ∈ [0, 1] (đổi 2026-12-03, Long duyệt D1, trước khi xem bất kỳ kết quả H2 nào; thay "Haiku v4" vì trên 150 video gán tay, trung bình Haiku + quy tắc có AUC 0,94-0,95 so với 0,91 của Haiku riêng):
  - H = điểm Haiku prompt **v6**: có + tin cậy 3 = 1; có + 2 = 0,75; có + 1 hoặc không + 1 = 0,5; không + 2 = 0,25; không + 3 = 0.
  - R = quy tắc đặc trưng mới (mục 3, Bước 1): 1 nếu ≥ 3 cắt, có âm thanh, và KHÔNG (`speech_ratio` ≥ 0,5 VÀ `tempo_strength` < 0,15); ngược lại 0.
- Mô hình: phần dư kỳ vọng ~ `beat_cut_R` × M + thời lượng + tốc độ cắt (+ tương tác của hai biến kiểm soát với M); hồi quy tuyến tính, sai số chuẩn cụm theo user.
- **Kết luận H2 dựa trên:** độ dốc của `beat_cut_R` tại M = 1 (video chắc chắn dựng theo nhạc), CI95% bằng bootstrap theo user (2.000 lần, seed 42). Hệ số tương tác báo cáo kèm để cho biết hiệu ứng có riêng cho video dựng theo nhạc không.
- Điều kiện dùng M: κ của câu hỏi có/không giữa Haiku v6 và nhãn tay trực tiếp (trang `/music`) ≥ 0,6. Nếu thấp hơn: dùng M = R (chỉ quy tắc đặc trưng), ghi rõ trong báo cáo.
- Phân tích độ nhạy (khám phá): nhóm con M = 1 (hồi quy riêng); M theo quy tắc đặc trưng; chỉ video Haiku tin cậy 3 (mô tả, mẫu nhỏ ~75); các biến `beat_cut_lag_ms`, `onset_strength_at_cut`, `av_xcorr_*`; bản không dùng thời lượng; bản bỏ followers.

### 1.2. Sản phẩm
**Ngắn hạn - cho nhà tuyển dụng:**
1. README tiếng Anh (bản chính) + `README.vi.md`: một câu kết luận kèm mức tin cậy, hình pipeline, bảng ablation H1, biểu đồ H2, heatmap H3, hạn chế, "Powered by SMP Challenge".
2. Báo cáo kỹ thuật `reports/p3_results.md` (tiếng Việt, sinh tự động từ file kết quả).
3. Demo công khai trên HF Spaces: tải video ngắn (≤ 60 s) → dòng thời gian cắt + lưới beat, `beat_cut_R`, tốc độ cắt, độ lệch cắt-beat, tỷ lệ lời nói/nhạc, OCR. **Không dự đoán viral, không dùng model train trên SMP, không lưu video tải lên.** Có nút EN/VI. ASR bỏ hoặc whisper tiny.
4. GIF của bản demo local có dự đoán (model SMP chỉ chạy local).
5. Notebook tóm tắt: **chỉ đọc file kết quả**, vẽ hình và diễn giải; xoá output chứa dữ liệu SMP trước khi commit.

**Dài hạn - học thuật:** báo cáo/bài viết tiếng Anh riêng, sau khi phần ngắn hạn ổn.

**Không đặt hạn chót.** Mỗi bước có giới hạn thời gian để dừng lại xem có sa lầy không; hết giờ thì dùng phương án dự phòng.

## 2. Đã có gì (đến 2026-12-04)

| Hạng mục | Trạng thái | Nguồn |
|---|---|---|
| P0 - kiểm kê dữ liệu, môi trường | Xong | `reports/p0_*.md` |
| P1 - pilot 300 video | Xong | `reports/p1_pilot.md` |
| Kiểm chứng phát hiện cắt | Xong: vòng mù κ(≥3 cắt) 0,70 | `reports/p1_cut_validation.md` |
| Gán tay 150 video | Xong (1 người gán) | `annotation/annotation_sheet.csv` |
| P2 - đặc trưng 4.000 video | Xong, 1 video lỗi | `data/features/` |
| Phân loại dạng video tự động | 8 nhóm cũ: CLIP 0,33; Qwen 0,26-0,31; Haiku 0,45; Sonnet 0,48. **Hai trục (v3): hình thức κ Haiku 0,60 / Sonnet 0,63; Haiku v3 đã gán đủ 4.000 video** ($1,43) | `reports/p1_video_type_vlm.md`, `data/labels/vlm/claude__claude-haiku-5-5__v3.jsonl` |
| Dựng theo nhạc (biến H2) | Long gán tay xong 150 video (`/music`, 57/148 có). κ: Haiku v4 0,72; Haiku v5 0,71; Sonnet v4 0,79; quy tắc đặc trưng mới 0,79; trung bình Haiku + quy tắc AUC 0,94-0,95 | `review_state.json` → `music`, mục Dựng theo nhạc trong báo cáo VLM |
| Tổng quan tài liệu về taxonomy | Xong, 16 tài liệu | `reports/lit_short_video_taxonomy.md` |
| Nhãn vượt kỳ vọng + tập giữ lại | Xong 2026-12-03: dev 3.400 / giữ lại 539 / loại 61; nhãn spline + độ phân tán (D4) | `reports/p2_expected_label.md`, `data/labels/split.parquet` |
| Điểm M (H2) | Haiku v6 trên 150 video: κ 0,75; M AUC 0,962. Đã chạy cho mẫu H2 (2.060 video dev, D5); chưa chạy phần còn lại của 4.000 video | `src/labeling/music_score.py`, báo cáo VLM |
| P3 (SMP) | H1 xong (ΔAUC +0,156), H2 xong (không phát hiện), caption check xong. **Còn:** H3, mở tập giữ lại, `p3_results.md` | `reports/p3_*.md` |
| Bộ TikTok tự thu (2026-12-03/04) | 2.812 video / 117 tài khoản, trích xuất đủ, Haiku v6 đủ. **Kế hoạch phân tích chờ duyệt** | `reports/analysis_plan_tiktok_self.md` |
| P4 | Chưa làm | - |

## 3. Lộ trình còn lại

### Bước 1 - Dạng video (giới hạn 1 tuần)
Đã chốt: **hai trục**.
- **Trục hình thức** (biến điều tiết H2/H3), 5 nhóm: nói · thao tác (process + asmr) · trình diễn (dance + skit + lipsync) · dựng nhạc (montage + transform) · ghi lại/khác (moment + other). Không thêm cờ chủ thể.
- **Trục ý định** (biến phụ, chỉ cho H3 khám phá), 4 nhóm: quảng bá · thông tin · giải trí · cá nhân. Showcase thuộc trục này (quảng bá), không còn là dạng hình thức.

Việc:
1. Sửa prompt VLM để gán cả hai trục; sửa `video_type_groups.py` (giữ 11 nhãn chi tiết để tra lại).
2. Ánh xạ nhãn tay 150 video sang hai trục (trục ý định cần Long gán bổ sung, hoặc suy từ nhãn cũ nếu đủ rõ).
3. Chạy Haiku cho 4.000 video (~$3-4); chạy Sonnet trên 150 video để báo cáo κ Haiku-Sonnet.
4. (thêm 2026-12-02) Long gán trực tiếp "dựng theo nhạc" có/không/không chắc cho 150 video ở trang `/music` (thứ tự xáo trộn, seed 42, không hiện nhãn cũ). Prompt v4: thêm câu hỏi này, frame lấy theo từng cảnh, thêm số đo cả video (số cắt, độ dài cảnh, độ mạnh nhịp). So κ trên 150 video rồi mới chạy v4 cho 4.000 video (~$1,5).
- **Xong khi:** mọi video có nhãn hai trục + báo cáo κ so với nhãn tay.
- **Không làm thêm:** tinh chỉnh prompt nhiều vòng, thử model khác.
- **Dự phòng nếu quá hạn:** dùng nhóm dựng nhạc theo quy tắc đặc trưng.

**Quy tắc gán "dựng theo nhạc"** (chốt cùng Long 2026-12-02 khi gán): nhạc có lời (rap, hát) = nhạc; trending sound có giọng nói không mô tả cảnh đang chiếu = nhạc; lời nói vài giây đầu rồi cảnh ghép trên nhạc = có (xét phần chiếm đa số); người làm video tự thuyết minh suốt video dù có nhạc nền nhỏ = không. Prompt cuối cùng là **v6** (đã chạy: D2, D5 ở mục 7).

**Quy tắc đặc trưng mới** (thay "lời nói < 50%", vì `speech_ratio` đo mọi giọng người, kể cả hát/rap): ≥ 3 cắt, có âm thanh, và KHÔNG (`speech_ratio` ≥ 0,5 VÀ `tempo_strength` < 0,15).

### Bước 2 - Nhãn vượt kỳ vọng (giới hạn 3-4 ngày)
- **Xong 2026-12-03.** Hồi quy popularity theo spline log(followers), ngày đăng, log(thời lượng); phần dư chia cho độ phân tán theo followers → z; top 20% z = vượt kỳ vọng (D4: bản tuyến tính để nhãn còn phụ thuộc followers). Bản không dùng thời lượng song song.
- Hồi quy và ngưỡng **chỉ fit trên phần train của từng fold** (transformer trong Pipeline).
- Tách **tập giữ lại**: ~15% bài mới nhất theo ngày đăng, loại user trùng; khoá lại tới cuối P3.
- Kiểm tra: phân phối phần dư, độ nhạy với ngưỡng 10/20/30%.
- **Xong khi:** có hàm tạo nhãn dùng trong CV + báo cáo mô tả nhãn.

### Bước 3 - Mô hình và kiểm định (giới hạn 2-3 tuần)
1. Bảng đặc trưng hợp nhất + bỏ đặc trưng gần hằng.
2. CV theo user (GroupKFold), seed 42.
3. LightGBM: baseline phần dư kiểm soát → + từng nhóm đặc trưng → toàn bộ. ΔAUC + bootstrap CI → **H1**.
4. Phân tích chính mục 1.1 → **H2**.
5. Grouped SHAP theo trục hình thức và trục ý định, FDR → **H3**.
6. Mọi kết quả có/không có duration.
7. Mở tập giữ lại **một lần** khi đã chốt mô hình.
- **Xong khi:** `reports/p3_results.md` sinh tự động, trả lời H1-H3.

### Bước 4 - Đóng gói
Theo mục 1.2. Kiểm tra trích dẫn (DOI), số liệu sinh tự động, không commit dữ liệu/đặc trưng/model.

## 4. Việc nền, không chặn tiến độ
- ~~Gán lại 30 video (độ nhất quán nội bộ)~~ và ~~hỏi ban tổ chức SMP định nghĩa `popularity`~~: **bỏ** (Long, 2026-12-05).
  - Hạn chế ghi trong README: nhãn tay chỉ có 1 người gán, chưa đo độ nhất quán nội bộ.
  - `popularity` chưa rõ định nghĩa, nên không đổi ngược ra lượt xem.
- INFORMS 2024 (nhãn share): tạm gác.

## 5. Chống lạc đề
- Dạng video là **công cụ** cho H2/H3, không phải sản phẩm.
- Không thêm đặc trưng mới trước khi có kết quả P3 đầu tiên.
- Không tối ưu AUC cho đẹp; mục tiêu là giải thích tương quan.
- Không đổi phân tích chính H2 sau khi xem kết quả; mọi thứ khác ghi là khám phá.
- Không mở tập giữ lại nhiều lần.
- Mỗi việc mới: ghi nó phục vụ H nào; không phục vụ H nào → mục 4 hoặc bỏ.

## 6. Rủi ro chính

| Rủi ro | Mức | Ứng phó |
|---|---|---|
| Nội dung gần như không thêm tín hiệu ngoài biến kiểm soát | Medium | Vẫn là kết quả; báo cáo ΔAUC kèm CI |
| Nhóm dựng nhạc ít mẫu cho H2 | Medium | Gộp montage + transform; nêu lực thống kê (\|ρ\| ≥ 0,12) |
| `popularity` không rõ đo gì | Medium | Không đổi ra lượt xem; hỏi ban tổ chức; nêu hạn chế |
| Followers đo sau khi video viral | Low-Medium | Bản bỏ followers; nêu hạn chế |
| Nhãn tay 1 người gán, trôi định nghĩa theo thời gian | Medium | Gán lại 30 video; báo cáo κ; độ nhạy nhãn tay vs nhãn model |
| Nhãn model (κ ~0,4-0,6) gây nhiễu biến điều tiết | Medium | Báo cáo κ Haiku-Sonnet và model-người; tài liệu cho thấy mức này phổ biến |

## 7. Ticket - làm tiếp từ đây (cập nhật 2026-12-04)

> **TẠM DỪNG phân tích trên SMP từ 2026-12-03 (Long quyết định).** Lý do: dữ liệu 2022-2023 có thể đã lỗi thời (thuật toán, trend, chuẩn mực nội dung thay đổi). Ưu tiên mới: **bổ sung dữ liệu gần đây hơn**, đo theo cùng cách để còn so sánh hai giai đoạn. Mọi kết quả SMP bên dưới giữ nguyên, chưa mở tập giữ lại. Khi quay lại: đọc phần dưới, việc còn dở là kế hoạch đo A-V (sự kiện chính trúng downbeat, khoá pha nhiều mức nhịp, 30 nhãn `/beat` mới) và H3.
> Việc đang làm: khảo sát nguồn dữ liệu (INFORMS 2024, dataset công khai gần đây, TikTok Research API, tự thu thập theo tài khoản), hỏi ban tổ chức SMP về `popularity` và nhãn test. Phát hiện từ 2 video tự tải (`data/external/manual/Download*.mp4`): bộ dò cắt bỏ sót chuyển cảnh kéo dài (vuốt/quăng); người dựng có thể theo mức nhịp khác bộ dò beat (89 vs 136 BPM); có dạng A-V "một chuyển cảnh trúng downbeat" mà đặc trưng hiện tại không đo.
> Đã có: `reports/data_sources_survey.md` (không dataset công khai nào vừa mới vừa đủ trường) và `reports/data_collection_design.md` (thu theo tài khoản; làm tay mục 4.2-4.3 hoặc bán tự động bằng yt-dlp mục 4.4). Long chốt 2026-12-03 (bảng đầu file thiết kế): bán tự động, lấy ít; cả VN và tiếng Anh/Mỹ; nhãn R-acc; 1.000 video. Còn Q5, Q7. Pilot 2026-12-03: 12 tài khoản, 10 đủ điều kiện, tải 141/142 video (11 bài ảnh trượt), tính vào mẫu chính (cờ `phase=pilot`). Tiếp: chạy pipeline trên video tự thu, báo cáo pilot, rồi Long sàng lọc ~55 tài khoản cho bản chính.
> **2026-12-04: bộ tự thu xong phần dữ liệu.** 132 tài khoản (131 liệt kê, 119 có mẫu), 3.175 file, **2.812 video trong khung có hình** (`reports/tiktok_data_check.md`). Trích xuất đủ mọi stage; Haiku v6 gán 2.812/2.812, 0 lỗi, ≈ $1,23 (`reports/haiku_plan_tiktok_self.md` mục 9). **Việc tiếp (cần Long chốt):** kế hoạch phân tích ghi trước đã soạn ở `reports/analysis_plan_tiktok_self.md` (H1-acc chính, H1-smp lặp, H2 lực thấp, độ nhạy, so sánh SMP); chờ Long quyết mục 9 (D-T1..D-T5), rồi ghi ngày + sha256 file vào đây và mới tính nhãn. Chưa xem quan hệ đặc trưng - nhãn.
> **2026-12-04 (sau): dựng đội 9 agent** (`.claude/agents/`, CLAUDE.md mục 13), rút gọn CLAUDE.md (145 → 95 dòng, bản cũ `logs/CLAUDE.md.bak`, lịch sử ở `docs/history/`), rà bảo mật lần 1. Đã sửa: bỏ IP Tailscale và đường dẫn cá nhân khỏi CLAUDE.md (đường dẫn chuyển sang `CLAUDE.local.md`, gitignored), bổ sung `.gitignore`, bỏ đọc key từ `<repo>/.env`. Sau đó Long quyết: A1 gitignore 5 báo cáo có tên tài khoản, A2 không công khai `src/collect/`; repo-optimizer đổi tên `QUY_TRINH.md` → `WORKFLOW.md`, gom code (H1/H2 SMP tái lập giống từng byte), ghim requirements, setuptools 84.1.0 (pip-audit sạch); report-writer viết lại README/README.vi/NOTICE (bảng license model, 3 mục unverified: trọng số EasyOCR, cardiffnlp, CLIP).
>
> **TICKET (mở 2026-12-04, làm tiếp từ đây):** sửa kế hoạch phân tích bộ tự thu theo spec `reports/analysis_plan_tiktok_self_review.md` (rà soát plan-reviewer + critic: 6 blocker S-1..S-6, 14 mục nên sửa N-1..N-14).
> 1. Long trả lời mục 4 của spec: đồng ý sửa; D-T1..D-T5 theo đề xuất đồng thuận; việc tay (video ghim, gán mù 60-100 video M); learning curve SMP (khuyên không đưa vào).
> 2. Sửa `reports/analysis_plan_tiktok_self.md` theo spec; thêm cột `entry_route` vào `accounts.csv`; tổng quát hoá code (N-9) + viết `src/labeling/acc_label.py` + tạo file fold; kiểm tra hồi quy SMP; devcheck.
> 3. `plan-reviewer` rà lại → ghi D-T + trạng thái vào kế hoạch → băm sha256 + ngày vào đây → mới tính nhãn (mục 5) rồi H1-acc. Vẫn chưa xem quan hệ đặc trưng - nhãn.
>
> **2026-12-05: Long trả lời mục 4 spec** (sau khi đọc `reports/analysis_plan_tiktok_self_explained.md`): (1) sửa toàn bộ S-1..S-6 + N-1..N-14; (2) D-T1..D-T5 theo đề xuất đồng thuận; (3) **làm (a)** ghi ID video ghim (việc tay của Long, trước khi tính nhãn), (b) gán mù M **tuỳ chọn** - không làm thì ghi hạn chế; (4) không đưa learning curve SMP vào kế hoạch này (backlog SMP, khám phá).
> Cùng ngày đã làm:
> - kế hoạch sửa theo spec (`reports/analysis_plan_tiktok_self.md`, bản nháp cũ ở `logs/`);
> - `src/labeling/acc_label.py` (đặc tả nhãn R-acc, chạy thử bằng lượt xem giả; mẫu khớp 2.812 / 117);
> - cột `entry_route`/`entry_hashtag` trong `accounts.csv`;
> - file fold `data/labels_tiktok_self/folds.parquet` (sha256 `3188906f…9008`);
> - `common.py` có `DS_LABELS`/`RESULTS`/`VLM_SUFFIX` theo bộ;
> - mẫu `annotation/pinned_tiktok.csv` (117 tài khoản).
>
> Phát hiện: hashtag mồi đúng chỉ có ở 6 caption → độ nhạy S-6 dùng cả họ `#transition…`/`#montage…` (54 video). Danh sách yt-dlp sắp theo ngày nên không dò được video ghim tự động.
>
> Cũng xong 2026-12-05:
> - repo-optimizer tổng quát hoá `src/model/*` (`label_source.py`); SMP H1/H2 giống từng byte;
> - plan-reviewer rà lại (`reports/analysis_plan_tiktok_self_rereview.md`): 4 mục A và 7 mục B, đã sửa hết trong kế hoạch và `acc_label.py`;
> - devcheck 0 lỗi.
>
> **Đổi quyết định cùng ngày (Long, 2026-12-05):** không làm việc tay (a) video ghim (ước ảnh hưởng ≈ 1% mẫu, Low) và (b) gán mù M; cả hai ghi vào hạn chế. Code video ghim đã gỡ khỏi `acc_label.py`; độ nhạy 11 bỏ. plan-reviewer rà lần cuối: sẵn sàng khoá.
>
> **KẾ HOẠCH ĐÃ KHOÁ 2026-12-05** (sha256):
> - `reports/analysis_plan_tiktok_self.md`: `048bab163507f697bc2596b050dd54a4a069f402e4d936f21461495b4bc625d9`
> - `src/labeling/acc_label.py`: `75885cce078bf4ee428d9734885ed46028392e6cabf09ce467f67d7cb275495b`
> - `data/labels_tiktok_self/folds.parquet`: `3188906fcc00078a086e2af12645040b90f17605cb62ba973c28a2a6d4d29008`
> - `src/model/label_source.py` (ghi để tra, không thuộc đặc tả): `2ff80eaa0e2ad54ad68b646350ebf880567164f439231b52a55bc8350cbea4bd`
>
> Môi trường: scikit-learn 1.9.1, LightGBM 4.7.0, numpy 2.4.6, pandas 3.1.2. Sửa sau khoá chỉ bằng phụ lục có ngày.
>
> **Việc tiếp:** statistician làm mục 8 kế hoạch, theo thứ tự:
> 1. mục 5: `t2_labels.md` + kiểm điều kiện T1/T2 → nếu kích hoạt thì ghi phụ lục;
> 2. H1-acc, H1-smp;
> 3. H2;
> 4. độ nhạy;
> 5. so sánh SMP.
>
> Dùng `fold_labels` và cờ `--plan-locked` (kiểm sha256 ở trên trước khi chạy).
>
> **Mục 5 xong 2026-12-05** (`-m src.labeling.t2_labels --plan-locked`, `reports/t2_labels.md`, `data/labels_tiktok_self/labels.parquet`).
> - **Điều kiện sửa nhãn: không kích hoạt** → R-acc giữ nguyên, không có phụ lục.
>   - T1: 12 tài khoản chiếm 19,3% nhãn dương (ngưỡng > 40%).
>   - T2: tỷ lệ dương theo ngũ phân vị s_a 18,0-23,0% (ngưỡng 10-30%).
> - **Nhãn dương:** R-acc 20,1% (564 video); R-smp 20,8%.
> - **Tài khoản:** 0 tài khoản bị loại vì < 12 bài tham chiếu; 112/117 tài khoản có cả hai lớp R-acc.
> - **Chồng lấn:** Jaccard R-acc / R-smp 0,40. R-smp còn gắn với tài khoản (21 tài khoản không có nhãn dương nào), đúng như dự kiến.
> - **Bước tiếp:** H1-acc → H1-smp.
>
> **Kế hoạch chạy xong 2026-12-05** (statistician; critic phản biện: không có lỗi tính toán hay rò rỉ; chạy lại sạch trùng 55/55 file).
> - Báo cáo: `reports/t3_h1.md`, `t3_h2.md`, `t3_sensitivity.md`, `t3_compare.md`, `t3_positive_control.md` (khám phá).
> - Phụ lục cách đọc khi thực thi: `reports/analysis_plan_tiktok_self_appendix.md`. File riêng để không đổi hash kế hoạch đã khoá.
> - **H1-acc (chính): chưa phát hiện.**
>   - ΔAUC +0,010 [-0,028; +0,049]; trung bình theo tài khoản +0,008 [-0,033; +0,045]; 0/5 seed chia fold đạt.
>   - Loại trừ được ΔAUC lớn hơn ~0,05-0,06. MDE 0,056.
>   - Tin cậy **Low** (hạ cơ học theo quy tắc).
>   - Δρ +0,075 có CI không chứa 0, nhưng một phần do baseline âm và không lặp lại ở bản không thời lượng; kết luận theo ΔAUC.
> - **H1-smp:** +0,040 [-0,011; +0,093], chưa đủ để gọi là nhất quán với SMP. Tín hiệu nằm ở giữa tài khoản (+0,090), không thấy trong tài khoản.
> - **H2:** +0,075 [-0,27; +0,41], không phát hiện.
> - **Đối chứng dương:** tín hiệu trong tài khoản cỡ ΔAUC ~0,045 được phát hiện ở 2/3 tổ hợp; cỡ ~0,11 thì 3/3. Lực vừa phải, khớp MDE.
> - **Còn mở:** H3 (sau H3 SMP); viết kết quả vào README/báo cáo cuối (report-writer).
>
> **2026-12-05 (sau):**
> - README EN/VI đã có kết quả bộ tự thu.
> - Long chọn hoàn tất SMP (H3 + mở tập giữ lại) và bỏ việc nền.
> - Kế hoạch `reports/p3_final_plan.md`: Long duyệt F1 (Haiku v6 cho bài tập giữ lại có ≥ 3 cắt) và F2 (H3 chỉ trên dev). plan-reviewer rà (`reports/p3_final_plan_review.md`): sửa P1-P3, N1-N9. P1 chốt lại danh sách API: **327 bài, ≈ $0,13** (trước ghi ~321, ≈ $0,15; vẫn trong phạm vi đã duyệt).
>
> **KẾ HOẠCH P3 CUỐI - KHOÁ 1 2026-12-05** (sha256):
> - `reports/p3_final_plan.md`: `ac015a2b50a2164aa52cffc451420e154fa4fa0893a96ea1b9e0fe242c9aa509`
> - Khoá 2 (code + dữ liệu đầu vào lượt mở tập giữ lại) ghi ở đây trước khi đọc `popularity` holdout thật.
>
> **Việc tiếp (theo mục 3.5 kế hoạch):** H3 (dev) → lượt API Haiku v6 327 bài → sửa `load_base` + hồi quy → chạy thử → critic → khoá 2 → mở tập giữ lại.
>
> **H3 xong 2026-12-05** (`-m src.model.p3_h3 --plan-locked`, `reports/p3_h3.md`; khám phá). OOF trùng `h1_oof.parquet` (chênh 0); chạy lại trùng byte. 12/12 q < 0,05 nhưng chỉ 7 có ε² ≥ 0,01 (6 nhóm trục hình thức + hình ảnh trục ý định); lớn nhất ASR theo hình thức ε² 0,144. Diễn giải "ngữ pháp" Low. Cách đọc: `reports/p3_final_plan_appendix.md` phụ lục 1.
> **Lượt API F1 xong 2026-12-05:** Haiku v6 327/327 thành công, 0 lỗi, **$0,1425** thực tế. v6 phủ 341/341 bài holdout có cắt. sha256 v6 trước `aebd4dda…3790a`, sau `911b15c2d29f2252a427ae435347de643b87273961a17ec29b056656f7c66f89`; backup `logs/claude__claude-haiku-5-5__v6.jsonl.2026-12-05.bak`. Chi API ngày 2026-12-05: $0,14 / $5.
>
> **Chuẩn bị mở tập giữ lại 2026-12-05:** sửa `load_base` (hồi quy byte trùng), viết `p3_holdout.py`, chạy thử nhãn giả đạt. Critic rà: chưa khoá 2, sửa A1-A4 + B1-B8 (đang làm). **Long duyệt 2026-12-05 định nghĩa mới "lỗi kỹ thuật"** (thay mục 3.5.7): lỗi xảy ra trước khi ghi xong mọi file kết quả **và** chưa có số nào hiện ra màn hình; chạy lại được, ghi phụ lục. Ghi vào `reports/p3_final_plan_appendix.md` phụ lục 2 trước khoá 2.
>
> **KẾ HOẠCH P3 CUỐI - KHOÁ 2 2026-12-05** (code + dữ liệu đầu vào lượt mở tập giữ lại; sha256):
> - `src/model/p3_holdout.py`: `dc6cc9ff40fef183761462474e484d7bbaa1ecc9ff8adb14536fe341f05a8299`
> - `src/labeling/expected_label.py`: `bcb1ffbb7062b8bdf3110a3536b2f5470ee588cca9cfd46856d4b29f5ae5bfcb`
> - `src/model/h1_ablation.py`: `ea8f9019dde91f4b2367d9969ca21d8f494c0de1b321d4c2569cdb0417e7db4b`
> - `src/model/features.py`: `7105a8414bb7f0655882483938ea2cddf2727704e89c5a4151f142ceb610aeb2`
> - `src/model/h2_beat.py`: `552581183026aa4cc469c32477a80e9ac281e0a399eda3301f2dc9f3edd616ee`
> - `src/labeling/music_score.py`: `0bc6e3b39dd06c7cda755be46059cbb3460c11aa25ab8483e38b6d0402558424`
> - `src/model/label_source.py`: `2ff80eaa0e2ad54ad68b646350ebf880567164f439231b52a55bc8350cbea4bd`
> - `src/model/bootstrap.py`: `65f1eb90ebeeb046428e67ae7e4585fadf076b13f21b4c03fdbba7d99a55b280`
> - `src/labeling/vlm_classify.py`: `675015049be6e3983484ccbed351519ac86de1e6e2de6fef30fa76c5a84c1f9f`
> - `src/extract/common.py`: `6d8f7896bc4f8a2241282cb37e9ed0318243480029ff70eb38b937a3e5f77a7c`
> - `src/labeling/plan_lock.py`: `5138a31b3ebbc7027b1e2b552bec0221412e8ba30e4883e289bedcf0cd6c7270`
> - `reports/p3_final_plan_appendix.md`: `27881c5543b687f3eadceb876dfa8505ade41d9938849d4792521241b4511d64`
> - `data/labels/split.parquet`: `f3e606e813de6ad5e3054043813673304e362b04a9d3965d06130aa013d45331`
> - `data/features/model_table.parquet`: `d4ff9702fd08e9092eaf78a8dcedae414f932801df3a0f41f32a4673f305af98`
> - `data/labels/vlm/claude__claude-haiku-5-5__v6.jsonl`: `911b15c2d29f2252a427ae435347de643b87273961a17ec29b056656f7c66f89`
> - `data/results/h1_oof.parquet`: `1182b6c496c999df80a019bb8dc1910777bd70eaa084b4bc757c7818261467ca`
> - `data/results/h1_summary.csv`: `4661bc19619efaac79a937558193be8b56a5e8df49c3ef4a3cbf5e1ce4dae275`
> - `data/results/p3_holdout_pred_frozen.parquet`: `136d761d774685cfaeaf5f4ea3252d35622bd37496385b95e5c4efd3874c86c4`
> - `data/raw/SMP-Video/train/SMP-Video_anonymized_popularity_train.jsonl`: `03b11c732062c9ec428c669e514de57c08fe5bd75658c421f06a7d72b989131b`
> - `data/raw/SMP-Video/video_file/train/metadata.jsonl` (không thuộc đặc tả, ghi để tra): `8746efbfe2605095bc02b7f2f7b8ab519ff7478d347fbfadaf95bb14e466bed7`
> - `src/devcheck.py` (không thuộc đặc tả, ghi để tra): `dcc32807ad4cfcb695995e705fc0afb1ec00442681603fb266e6dbbeee62a5bd`
> - `tests/test_p3_holdout_guard.py` (không thuộc đặc tả, ghi để tra): `6eafbdebfb6d075f1886881a9e049b4e685b7892d4caff0ba296eb1d59a19a9e`
> - `tests/test_holdout_guard.py` (không thuộc đặc tả, ghi để tra): `dd123ad499c279baaf2085ae04cee592e1b87f75e1994bd79b11022f84f2b036`
> - `src/model/p3_null_calibration.py` (không thuộc đặc tả, ghi để tra): `844853a791be7db8745790722ccdce5ed840484456c6561c68e726495bb6a859`
>
> Môi trường: sklearn 1.9.1, LightGBM 4.7.0, numpy 2.4.6, pandas 3.1.2, statsmodels 0.15.0. Phụ lục 2 (quy tắc mở, cách đọc, hiệu chuẩn null đạt) đã băm ở trên. Mở bằng `-m src.model.p3_holdout --plan-locked`, một lần.
>
> **TẬP GIỮ LẠI ĐÃ MỞ 2026-12-05 13:20-13:27, một lần** (`logs/p3_holdout_reads.jsonl`: start → h1_done → complete; dự đoán trùng bản đóng băng; không lỗi). Báo cáo `reports/p3_holdout.md`.
> - **H1 lặp lại trên tập giữ lại** (bản có thời lượng, ngưỡng dev): ΔAUC **+0,155** [+0,073; +0,237], AUC all 0,688; ước lượng dev +0,156 nằm trong CI. Không thời lượng +0,138 [+0,051; +0,225]. Độ nhạy ngưỡng trong holdout +0,173 / +0,150. Nhãn dương 104/539 (19,3%). CI AUC baseline chứa 0,5 → không hạ bậc. Tin cậy **Medium**.
> - **H2 không phát hiện:** độ dốc tại M = 1 +0,018 [-1,21; +1,23] (341 bài); không thời lượng -0,061; M = R +0,035. Tin cậy Low.
> - Từ đây mọi dùng thêm `popularity` holdout là hậu kiểm.
> - **P3 XONG 2026-12-05:** `reports/p3_results.md` (sinh bởi `src.explain.p3_results`, kiểm hash kết quả holdout); critic phản biện diễn giải, đã sửa P1-P4, N1-N10. README EN/VI cập nhật mục SMP P3. Diễn giải chính: H1 Medium cho nhận định thống kê; ý nghĩa "nội dung" Low vì ~1 bài/user không tách được video khỏi tài khoản/người tạo/thị trường; chưa xác định nhóm nào mang tín hiệu.
> - **Việc tiếp có thể làm (cần Long chọn):** (a) hậu kiểm trên dev: thay đặc trưng nội dung bằng biến "loại tài khoản" (cụm chủ đề + quốc gia + ngôn ngữ) xem AUC có gần 0,69 không (critic Q1; khám phá, không API); (b) P4: README/demo HF Spaces; (c) security-auditor trước khi công khai repo.
>
> **Long 2026-12-05: làm kế hoạch vùng tham chiếu thực hành** (`reports/practical_ranges_plan.md`; bỏ hậu kiểm "loại tài khoản" vì 1 bài/user khiến biến tài khoản chỉ dựng được từ chính nội dung). Long duyệt: **hai pipeline riêng** - bản đồ giữa các kênh (SMP, kiểm phụ giữa kênh bộ tự thu) và hướng dẫn trong kênh (bộ tự thu, so trong từng kênh, gồm cả độ lệch so với mức thường của kênh); đầu ra gọi "vượt kỳ vọng" / "vượt mức thường của kênh", không gọi "viral". D1 = 5 điểm %; D2 = có (mục riêng); D3 = giữ 8 cặp ghi trước; D4 = chỉ vùng lặp lại trong kênh vào hướng dẫn; D5 = quyết công cụ kiểm tra sau khi thấy bảng. Chờ plan-reviewer → sửa → khoá → chạy.
>
> **Kế hoạch vùng thực hành:** plan-reviewer rà hai lần (`reports/practical_ranges_plan_review.md`; lần hai PS1-PS3, NS1-NS6 đã áp). Đổi so với bản Long xem: họ BH chính 22 đặc trưng chính, phụ là họ riêng; FWER mục tiêu 5%, dừng nếu > 10%; ALE giữ cố định dưới null. Không đổi D1-D5.
>
> **KẾ HOẠCH VÙNG THỰC HÀNH - KHOÁ 1 2026-12-05** (sha256):
> - `reports/practical_ranges_plan.md`: `fb554dc44b277e2483d9940a580edaf6c0ed311b68a728e347fc0be7d1a57a98`
> - `data/features/model_table.parquet`: `d4ff9702fd08e9092eaf78a8dcedae414f932801df3a0f41f32a4673f305af98`
> - `data/features_tiktok_self/model_table.parquet`: `899d14de0e5e26bf4063be097ff8d3d17941cc595eade69ec2bc1dd640ad5936`
> - `data/results/h1_oof.parquet`: `1182b6c496c999df80a019bb8dc1910777bd70eaa084b4bc757c7818261467ca`
> - `data/results/p3_holdout_pred.parquet`: `f7dac6d92a9cff15cb1f84898963878eab1bfe1ba498386f9af9b8113464b9bf`
> - `data/labels_tiktok_self/labels.parquet`: `8a1ec1b79736925d7ab20e42196f64cb7363f9179b11a5ff9c02c41bc55369f0`
> - `data/labels/split.parquet`: `f3e606e813de6ad5e3054043813673304e362b04a9d3965d06130aa013d45331`
> - `data/labels_tiktok_self/folds.parquet`: `3188906fcc00078a086e2af12645040b90f17605cb62ba973c28a2a6d4d29008`
> - `data/external/tiktok/accounts.csv`: `38756aa59da47fa87745fbb0b3102f79cad3a5f319f885957a188b98bf503bad`
> - `data/raw/SMP-Video/train/SMP-Video_anonymized_popularity_train.jsonl`: `03b11c732062c9ec428c669e514de57c08fe5bd75658c421f06a7d72b989131b`
> - `src/labeling/expected_label.py`: `bcb1ffbb7062b8bdf3110a3536b2f5470ee588cca9cfd46856d4b29f5ae5bfcb`
> - `src/model/h1_ablation.py`: `ea8f9019dde91f4b2367d9969ca21d8f494c0de1b321d4c2569cdb0417e7db4b`
> - `src/model/features.py`: `7105a8414bb7f0655882483938ea2cddf2727704e89c5a4151f142ceb610aeb2`
> - `src/labeling/acc_label.py`: `75885cce078bf4ee428d9734885ed46028392e6cabf09ce467f67d7cb275495b`
>
> Khoá 2 (code `pr_*.py`) ghi sau khi chạy thử bằng nhãn hoán vị.
>
> **Chạy thử vùng thực hành xong** (Bước 0: mọi ứng viên A có MDE trong kênh 8-16 điểm %, B2 11-20 → theo D4 vùng A nếu có sẽ là "chưa đủ lực trong kênh"; null A FWER 8,0%, null B 4,0%; đối chứng dương A ở 5 điểm % chỉ phát hiện 2%). Coordinator chấp nhận các cách đọc R25-R27, R4 (chốt trước kết quả thật, phụ lục 1). Khối khoá nằm trong `pr_common.py`, không sửa `plan_lock.py` (để giữ khoá P3).
>
> **KẾ HOẠCH VÙNG THỰC HÀNH - KHOÁ 2 2026-12-05** (code + phụ lục + ranh giới; sha256):
> - `src/model/pr_common.py`: `e53865730c0f3c36baf13737a367acd47e525b21828c89a29d7862772c49f0cb`
> - `src/model/pr_smp.py`: `c3a78f44aea9383be8d577d3241c8a9f0eb003c1c752306c30b3ab3cf92bf63a`
> - `src/model/pr_self.py`: `faf7de01ca1a76a1efda8cc7fd55e01d381bb8205a22196cee57e96fb9529409`
> - `src/model/pr_report.py`: `89a493d48a7bc8852306556148f4f0a178214f8d0ed9b63fdb142bf5cb6b52fe`
> - `src/labeling/plan_lock.py`: `5138a31b3ebbc7027b1e2b552bec0221412e8ba30e4883e289bedcf0cd6c7270`
> - `src/model/bootstrap.py`: `65f1eb90ebeeb046428e67ae7e4585fadf076b13f21b4c03fdbba7d99a55b280`
> - `src/model/label_source.py`: `2ff80eaa0e2ad54ad68b646350ebf880567164f439231b52a55bc8350cbea4bd`
> - `src/extract/common.py`: `6d8f7896bc4f8a2241282cb37e9ed0318243480029ff70eb38b937a3e5f77a7c`
> - `reports/practical_ranges_plan_appendix.md`: `64e03a5de4fb96b682485454b75c264862837497647582847c3b265396b91290`
> - `data/results/pr_bins.json`: `346de704a91d38506d3ab33f92b2c9f1ce4b4f2e3a49570d78207388bec7d475`
> - `data/results_tiktok_self/pr_step0_b1.csv`: `4ab0400057d5d00c52afc2d99ccb118f41836f2674248e1b2311bbd04fb28aef`
> - `data/results_tiktok_self/pr_step0_b2.csv`: `a07b865c6f3fa5dd499b5ab3f8cdb3806d22bb9b51103b6c004b5513bec98a45`
> - `data/results_tiktok_self/pr_step0_meta.json`: `ff9edcf4259e87e1176c3ccd23a6c9ddc3f7f893ac2c3cba5782972047489536`
>
> **Vùng thực hành chạy thật xong 2026-12-05** (`reports/practical_ranges.md`; null A 4,5%, null B 4,5%; nhãn OOF trùng H1). Critic phản biện; sửa câu chữ sau kết quả + hậu kiểm `beat_cut_R_excess` ghi ở phụ lục 2. Hash mới sau sửa câu chữ (không đổi số): `src/model/pr_report.py` `9f7017e18857ddc1e8ce9073241cf23915ec2f9873d368a7603d6f419d1a64e1` (khoá 2 là `89a493d4…`; lượt thật vì vậy không chạy lại được, chỉ `--report-only`); `reports/practical_ranges_plan_appendix.md` `08e80b289b369ef680ae171ed27472448c000d8e2aec20d976d9d7d56a5530b0`.
> - **Kết quả:** giữa kênh (SMP) 8 vùng A = 4 tín hiệu (tối/tương phản thấp, bão hoà cao, không mặt người, `beat_cut_R` thô thấp = nhiều cắt), đều "chưa đủ lực trong kênh", Low. Trong kênh: chỉ `video_duration` (dài hơn mức thường của kênh, +5,1 điểm %, q 0,046) nhưng không qua hai độ nhạy → README ghi Low. Hình ảnh/âm thanh/A-V: không ngưỡng nào áp được trong kênh. 8 cặp hình × âm: không cặp nào đạt (loại trừ tương tác > ~10-20 điểm %). README EN/VI có mục mới, không ngưỡng số.
> - **Rà trước công khai 2026-12-05** (security-auditor): sửa mục chặn C1, bỏ ranh giới số SMP khỏi `reports/practical_ranges.md` (phụ lục 3). Sửa thêm N1-N7: bỏ IP Tailscale và 1 pid khỏi `docs/history/`, bỏ đường dẫn luận văn cũ khỏi `.claude/agents/research-advisor.md`, `validate_cuts` chỉ in bảng theo video khi có `--per-video`, câu điều khoản TikTok + `LICENSE` (MIT) trong README, tách yt-dlp/curl_cffi sang `requirements.collect.txt` (gitignore), thêm lớp phòng hờ `.gitignore`. Quét lại 136 file sẽ commit: không bí mật, IP, id, handle. Long chọn MIT, bỏ bớt thông tin cá nhân khỏi CLAUDE.md/guide.html/docs (chuyển sang `CLAUDE.local.md`). `git init` 2026-12-05 (nhánh main, email noreply); `git status` khớp đúng 136 file đã rà; **chưa commit, chưa push**. Hash mới: `src/model/pr_report.py` `98b3457f17aec34a67e6464a8b1a719dfdb4185974206d1c8d7021878a1f4066`, `reports/practical_ranges_plan_appendix.md` `bf7d9a7e8439b00df6c1ad91ffa2e1f7a4caa5b033a8b984bf63b248e1013ba9`.
> - **Việc tiếp có thể:** Long duyệt rồi `git init` + push; P4 demo (D5: công cụ kiểm tra ít giá trị vì không có vùng trong kênh).
> - **Trần chi phí API ngày 2026-12-05: $5** (Long).

**Rule:** mọi lần gọi API trả phí (Claude API) phải được Long đồng ý cho đúng lần chạy đó, nêu model, số video, chi phí ước tính.

Đã quyết 2026-12-03:
- [x] D1 - M = (Haiku v6 + quy tắc đặc trưng) / 2 (mục 1.1 đã sửa).
- [x] D2 - Haiku v6 chỉ chạy 150 video (xong, 0 lỗi): κ 0,75 (đạt điều kiện ≥ 0,6), M AUC 0,962, κ 0,80.
- [x] D3 - Bước 2 xong: `reports/p2_expected_label.md`, `data/labels/split.parquet`.
- [x] D4 - Nhãn = spline + độ phân tán (z), thay bản tuyến tính vì bản đó để tỷ lệ viral 5,5% ở nhóm followers cao nhất.

- [x] D5 - Haiku v6 chạy mẫu H2 (1.970 video, 0 lỗi, ~$0,8 ước theo token so với lượt v3): đủ M cho 2.060 video.

Kết quả Bước 3 (2026-12-03, tập phát triển, tập giữ lại chưa mở):
- 3.1 Bảng đặc trưng: `reports/p3_features.md`. Bỏ gần hằng `has_audio`, `is_silent`, `caption_emojis`. **Loại `suggested_words` vì nghi rò rỉ** (từ gợi ý tìm kiếm do TikTok sinh; AUC đơn biến 0,65; lần chạy đầu có nó cho ΔAUC +0,23).
- 3.3 **H1 đạt:** ΔAUC(all - baseline) +0,156 [+0,123; +0,188] (có thời lượng), +0,128 [+0,095; +0,162] (không). Đóng góp riêng có CI > 0: hình ảnh +0,021, caption +0,023; A-V sync riêng lẻ +0,043 nhưng trùng với nhóm khác. `reports/p3_h1.md`.
- 3.4 **H2 không phát hiện:** độ dốc `beat_cut_R` tại M = 1 = +0,160 z, CI [-0,239; +0,586]; 1 SD R ↔ [-0,045; +0,110] SD z. Độ nhạy đều chứa 0. `reports/p3_h2.md`.

Kế hoạch A-V (Long đồng ý 2026-12-03), vì `beat_cut_R` không phân biệt được video dựng theo nhạc (khoá pha p < 0,05: 16% ở M = 1, 17% ở cả mẫu):
- A1. **Long gán `/beat` trên PC** (40 video M = 1, ngoài 150 video cũ, 20 R cao / 20 R thấp, mù; `annotation/beat_queue.json` từ `-m src.labeling.make_beat_queue`; kết quả `review_state.json` → `beatsync`). Mở `app\annotate\start_annotate.bat` rồi vào `http://<IP Tailscale>:8501/beat` trên PC (server in địa chỉ khi bật).
- A2. **Xong 2026-12-03**: `src/extract/beat_align.py` (stage `beat_align`, 3.999 video). Lưới beat chỉ từ âm thanh, độ lệch cố định `LAG_S` (tạm 0), mức nền bằng dịch vòng chuỗi cắt → `ba_excess`. Phát hiện: R cũ cho cắt lệch nửa beat R = 1 (cho phép pha tuỳ ý); pha cắt gộp ở M = 1 gần phẳng (R gộp 0,036), M = 0 có đỉnh nhẹ (0,093) do onset sinh ra tại điểm cắt khi cảnh có âm thanh riêng. `ba_excess` trung bình ~0,02 ở mọi nhóm M → dựng khớp beat hiếm hoặc pipeline đo không tới.
- A3. **Xong 2026-12-03** (`-m src.labeling.validate_beat`, `reports/p3_beat_validation.md`), 40/40 nhãn: khớp 8, một phần 10, không 17, không đánh giá được 5. Tầng R cũ cao có 6/20 khớp, tầng thấp 2/20. Không thước đo nào đạt: AUC (khớp + một phần vs không) 0,49-0,61; khớp vs không (phụ, n = 25) tốt nhất R cũ 0,73 [0,50; 0,94], mới 0,62, kết hợp (`bh_*`, định nghĩa sau 25 nhãn) 0,60-0,63. → Giữ R cũ cho H2 (đã ghi trước); **không** chạy H2b với thước đo mới (không tốt hơn). H2 phải báo cáo kèm: thước đo khớp beat chỉ phân biệt yếu (AUC ~0,7) → tương quan thật có thể bị pha loãng. Dựng khớp beat không hiếm: ước khoảng 20% video dựng theo nhạc khớp rõ, thêm ~25% một phần (Low, mẫu phân tầng 40). Kết luận "hiếm" rút từ pha gộp là sai.
- A3b. **Beat This!** (`src/extract/beat_this_beats.py`, MIT, 40 video, 2026-12-03): tiêu chí ghi trước `bt_excess` AUC (khớp vs không) ≥ 0,80 → **không đạt** (0,62 [0,33; 0,89]). Phụ: R trên lưới Beat This! 0,78 [0,51; 1,00]. Mô tả 8 video khớp: 5 khoá pha rõ nhưng độ lệch -136…+83 ms (dung sai ±60 ms bỏ sót); 2 sai quãng tempo (55,6 / 214 BPM). Không dùng cho H2. Muốn đi tiếp phải ghi trước thước đo mới (vd. R trên lưới Beat This! có xử lý quãng tempo) và kiểm chứng trên ~20 nhãn **mới**.
- B. CLIP + embedding âm thanh + ImageBind (khớp ngữ nghĩa A-V, ghi NOTICE: CC-BY-NC), khớp chuyển động-năng lượng âm thanh, hook 3 giây đầu.
- C. H2b (thước đo mới, ghi rõ là bổ sung sau H2) + khám phá A-V theo dạng video, FDR. Kết quả H2 gốc giữ nguyên.

Việc tiếp theo:
1. Bước 3.5 - H3 (khám phá): grouped SHAP theo trục hình thức/ý định (Haiku v3), FDR.
2. ~~Xem lại vì sao caption/tag mạnh~~ - xong 2026-12-03 (`reports/p3_caption_check.md`, `-m src.explain.caption_check`): tín hiệu nằm ở embedding (+0,135), không phải số đo đơn giản (+0,053); giảm còn +0,063 khi đã biết hình thức + ý định Haiku v3, +0,024 khi đã có mọi nhóm nội dung khác, +0,012 (CI chứa 0) khi thêm cả quốc gia. Từ gắn với nhãn thấp mang giọng doanh nghiệp (our, us, follow, health), nhãn cao là chủ đề đời sống (cooking, homedecor, aesthetic). → Caption chủ yếu đại diện **chủ đề/ý định** của video, không thấy dấu hiệu rò rỉ. Diễn giải H1: phần lớn tín hiệu nội dung là "video về cái gì", không phải "dựng thế nào". Câu hỏi mở: có nên thêm quốc gia vào biến kiểm soát của nhãn không (quốc gia một mình +0,041).
3. Chốt mô hình → mở tập giữ lại **một lần** (3.7).
4. Viết phần Hạn chế dần: trục ý định chỉ suy từ nhãn cũ; nhãn tay 1 người; `speech_ratio` gồm cả hát; trần của `popularity`; `suggested_words` bị loại.

Việc nền:
- Từ 2026-12-09: gán lại 30 video (đo nhất quán nội bộ). Không có người gán thứ hai.
- Hỏi ban tổ chức SMP định nghĩa `popularity`.

Trạng thái kỹ thuật:
- Server gán nhãn: đã tắt cuối phiên; bật lại bằng `app\annotate\start_annotate.bat` (trang `/`, `/guide`, `/review`, `/music`, `/beat`).
- Nhãn hình thức/ý định dùng **v3** (v4 làm κ hình thức của Haiku giảm 0,60 → 0,48); câu hỏi dựng theo nhạc dùng **v6**.
- Kết quả VLM: `data/labels/vlm/<backend>__<model>__<version>.jsonl`; báo cáo `reports/p1_video_type_vlm.md` (sinh lại bằng `evaluate`, không tốn API).
