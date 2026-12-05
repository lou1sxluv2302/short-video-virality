# Tổng quan tài liệu: phân loại dạng/thể loại video ngắn

Ngày: 2026-12-02. Phạm vi: bài peer-reviewed và preprint arXiv về TikTok/Douyin/video ngắn, tập trung vào bộ nhãn dạng video, cách xây dựng, độ tin cậy giữa người gán, gán tự động bằng model, và liên hệ với engagement.

**Cách xác minh.** Mọi tài liệu dưới đây đều được mở thật (trang publisher, PMC, arXiv, IJoC, hoặc Crossref API). Cột "Xác minh" ghi mức đã đọc:
- **Toàn văn**: đã đọc phần phương pháp/kết quả (PDF hoặc HTML).
- **Toàn văn một phần**: đọc được một phần, có ghi rõ phần nào chưa đọc.
- **Abstract**: chỉ đọc abstract/metadata. Không dùng số liệu ngoài abstract.
- **Metadata**: chỉ xác nhận bài tồn tại (Crossref), không dùng nội dung để rút số liệu.

Hạn chế của lần tìm này: Semantic Scholar API trả lỗi 429 nên chủ yếu dùng OpenAlex, Crossref và tìm kiếm web. Không tra được CNKI nên thiếu tài liệu tiếng Trung về Douyin/Kuaishou. Nhiều bài về gán bằng LLM là preprint arXiv năm 2026, **chưa qua bình duyệt**.

---

## 1. Tóm tắt

- **Không có taxonomy chuẩn chung.** Mỗi nghiên cứu tự xây bộ nhãn theo lĩnh vực (y tế, khoa học, tin tức, thương hiệu, influencer). Số nhóm thường từ 4 đến 8. Nhãn lặp lại nhiều nhất là: nói trước camera (talking head, plain speaking, oral speech), trình diễn (dance, lip-sync, skit), trình bày/thao tác (demonstrating, "watch as I do this", tutorial), và tổng hợp/dựng (compilation, montage). **(High)**
- **Có tách trục hình thức với chức năng/ý định.** Zeng và cộng sự (2021) tách rõ "form" (demonstrating, plain speaking, performing, duet) với "communicative function" (entertaining, educational, visually satisfying). Vázquez-Herrero và cộng sự (2023) tách "Purpose" (thông tin, **quảng bá/quảng cáo sản phẩm**, hài, trend, cá nhân) với "Language and format". Theo các tài liệu này, "showcase" của dự án thuộc trục **ý định**, không thuộc trục hình thức. **(High)**
- **Gộp dance, lip-sync và skit thành "trình diễn" đã có tiền lệ.** Zeng và cộng sự (2021) định nghĩa "performing" là video có dance routine, lip-sync hoặc comedy skit. Laor và Galily (2025) cũng gộp "dancing or lip-syncing" thành một nhóm. **(High)**
- **Người gán với người gán đạt độ tin cậy cao khi nhãn mô tả hình thức cụ thể, và thấp khi nhãn trừu tượng.** Ví dụ: Li và cộng sự (2021) đạt Krippendorff α 0,91-1,00 cho 7 dạng video; Zeng và cộng sự (2021) đạt κ 0,82 cho trục form. Ngược lại, "style" của Ling và cộng sự (2022) chỉ đạt Fleiss κ 0,63; nhóm biến "presenter" của Paekivi và Karjus (2026) chỉ đạt α 0,45; hai chuyên gia trong Ancis và cộng sự (2026) chỉ đạt κ 0,42 với nhau. Một vòng sửa tiêu chí có thể nâng α từ 0,592 lên 0,956 (Christiansen và cộng sự, 2025). **(Medium-High)**
- **Model gán so với người thường chỉ đạt mức trung bình với biến cần diễn giải.** Gemini 2.5 Pro so với người: κ 0,41, accuracy 0,43 trên 77 biến cấu trúc (Paekivi và Karjus, 2026). Pipeline VLM+LLM so với chuyên gia: κ 0,40, xấp xỉ mức hai chuyên gia đạt với nhau (0,42) (Ancis và cộng sự, 2026). Với 6 model mở trên video tin tức TikTok, chỉ 12% trong 252 tổ hợp model × đầu vào đạt α ≥ 0,667 (Pipal và cộng sự, 2026). Nhãn đơn giản hơn thì cao hơn: nhãn nhị phân "fear" đạt κ 0,81 (Shin và cộng sự, 2026), chủ đề theo hashtag đạt κ 0,81-0,86 (Zhu và Gligoric, 2026). Mức κ 0,45-0,48 (8 nhóm) và 0,62 (5 nhóm) của dự án nằm trong vùng này. **(Medium)**
- **Rất ít bài nối dạng video với engagement, và kết quả không nhất quán.** Li và cộng sự (2021): video dance có số share cao nhất, nhưng views, likes và comments không khác nhau giữa các dạng. Laor và Galily (2025): video thuộc challenge có ít like hơn. Ling và cộng sự (2022): số follower là yếu tố dự báo mạnh nhất. Paekivi và Karjus (2026): "video format" có nằm trong top 10 biến dự báo nhưng không công bố hệ số. **Không tìm thấy bài nào** đo dạng video so với mức lan truyền *kỳ vọng theo quy mô tài khoản*. Đây là khoảng trống mà dự án có thể lấp. **(Medium)**
- **Đặc điểm chủ thể nên là một trục riêng.** Ling và cộng sự (2022) code "Subject" (object/character/scene/screen recording, có cờ trẻ em và thú cưng) tách khỏi "Style". Vì vậy "moment" (thú cưng, trẻ em, bất ngờ) của dự án nên tách thành cờ chủ thể, không gộp vào một nhóm hình thức. **(Medium)**

---

## 2. Bảng tài liệu

| # | Trích dẫn | Nền tảng | n video | Bộ nhãn (tóm tắt) | Cách xây dựng | Độ tin cậy giữa người gán | Liên hệ engagement | DOI/URL | Xác minh |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Schellewald (2021) | TikTok | 700 video "điển hình" sau 6 tháng | 6 *communicative forms*: comedic, documentary, communal, explanatory, interactive, meta. Kèm 5 biến hình thức: Ensemble, Stage, Audio (original/reused sound/song), Visual, Edit (one continuous shot / two-scene / three-scene / montage of shots) | Dân tộc học số (01-06/2020), 96 cụm → 64 nhóm → 6 dạng, phân tích nội dung định tính theo 3 chiều meme của Shifman (content/form/stance) | Không báo cáo (định tính, 1 tác giả) | Không | https://ijoc.org/index.php/ijoc/article/view/16414 | Toàn văn |
| 2 | Zeng, Schäfer & Allgaier (2021) | TikTok (khoa học) | 1.368 video; 200 video code chuẩn hoá | **Form**: demonstrating (71%), plain speaking (15%), performing (dance/lip-sync/skit, 11%), duet (5%), other. **Content**: science in making, facts explained, techno-science objects, being scientist... **Function**: entertaining (62%), educational (37%), visually satisfying (10%), other. Form/content/function không loại trừ nhau | Open coding quy nạp trên 100 video → gom thành nhóm cao hơn (Mayring) → codebook có ví dụ; trợ lý nghiên cứu code 200 video | Cohen's κ: discipline 0,87; content 0,81; form 0,82; function 0,79. Lưu ý: hai người được tính là đồng ý nếu có ≥ 1 giá trị chung | Có, nhưng theo **loại tài khoản**, không theo form | https://ijoc.org/index.php/ijoc/article/download/14547/3497 | Toàn văn |
| 3 | Li, Guan, Hammond & Berrey (2021) | TikTok (COVID, tài khoản chính thức) | 331 | 7 *video type*: acting, animated infographic, documentary, news, oral speech, pictorial slideshow, TikTok dance | Phân tích nội dung định lượng, 2 người gán | Krippendorff α trên ~30% (n = 100): acting 0,95; animated infographic 1,00; documentary 0,91; news 0,98; oral speech 1,00; slideshow 1,00; dance 1,00 | **Có**: share khác nhau theo dạng, F(6, 322) = 4,13, p = 0,001, dance cao nhất (TB 15.687). Views/likes/comments không khác | https://doi.org/10.1093/her/cyab010 | Toàn văn (trang OUP) |
| 4 | Ling, Blackburn, De Cristofaro & Stringhini (2022) | TikTok (trending) | 400 (200 viral / 200 non-viral, từ 20 hashtag) | Subject (object, character [cờ trẻ em, người khuyết tật, thú cưng], scene, screen recording); Scale (close-up/medium/long); Point of view (1st/2nd/3rd); Text; Emotion; **Style** (duets, cringe, challenges, "không giới hạn") | Hỗn hợp: 3 tác giả code quy nạp + suy diễn từ giả thuyết và tài liệu về image meme; tác giả 1 code phần còn lại | Fleiss κ trên 20 video: Subject 0,89; Scale 0,89; POV 0,81; Text 0,89; Emotion 0,69; Style 0,63 | **Có**: LR AUC 0,93; chỉ creator 0,86, chỉ content 0,81. Follower mạnh nhất; có text: 67% viral so với 30% non-viral | https://doi.org/10.1145/3501247.3531551 (arXiv 2111.02452) | Toàn văn (bản arXiv) |
| 5 | Christiansen et al. (2025) | TikTok (influencer sức khoẻ tâm thần) | 398 | *Visual format*: talking head (67%), compilations (13%), greenscreen (6%), "watch as I do this" (~5%), enactment (3%), stitch (3%), duet (2%). Một video có thể có nhiều format | Quy nạp, liên tục; nhãn format chốt khi thảo luận với nhóm tư vấn người trẻ; codebook công khai trên OSF | 4 người (2 chuyên gia, 2 thành viên nhóm tư vấn) trên 10% mẫu: format vòng 1 α 0,592 (80%); **vòng 2 sau khi sửa tiêu chí α 0,956** (98%) | Không (chỉ lọc ≥ 20 like) | https://doi.org/10.1111/hex.70226 | Toàn văn (PMC) |
| 6 | Laor & Galily (2025) | TikTok (influencer Gen Z, Israel) | 360 (abstract ghi 400) | Format: sketch, dance, lip-sync, tutorial, challenge; báo cáo: challenge 60%, dance/lip-sync 50%, skit 16% | Codebook 33 mục, 3 người gán | Cohen's κ 0,86 (gộp chung), 10% mẫu được code đôi | **Có**: video thuộc challenge TB ~33.235 like, video khác ~121.704 like (Welch t(145,5) = 2,313, p = 0,022); SD rất lớn | https://doi.org/10.3390/info16110953 | Toàn văn (MDPI) |
| 7 | Vizcaíno-Verdú & Abidin (2022) | TikTok (#MusicChallenge) | 150 | Codebook: image, audio, text, storytelling, in-group affiliation (nostalgia, expertise, friendship, citizenship, age) | Phân tích nội dung định tính, 4 ngôn ngữ | Không rõ (chỉ đọc abstract) | Không | https://ijoc.org/index.php/ijoc/article/view/18141 | Abstract |
| 8 | Grzenkowicz & Wildfeuer (2025) | TikTok | 20 | Lược đồ đa tầng: shot, cut, visual object, written/spoken language, sound, music, filter, eventuality. Không phải taxonomy thể loại | Suy diễn từ lý thuyết đa phương thức, gán trên ELAN | Cohen's κ cho 5 tầng (music, adjustment, camera angle/framing/movement), "nhìn chung tốt", framing chỉ ở mức "barely moderate"; 2 tác giả gán | Không | https://doi.org/10.1093/llc/fqaf047 | Toàn văn một phần |
| 9 | Vázquez-Herrero, Negreira-Rey & Klug (2023) | TikTok (báo chí) | Không áp dụng (bài phương pháp) | Bảng tham số: **Purpose** (Information: news/headlines/explanation/summary & rankings; **Promotion: content promotion, advertising (product)**; Humor; Trends: dance, challenge; Personal: daily life) tách khỏi **Language and format** (edition, filters, used elements, audio type, branding) | Đề xuất khung, khuyến nghị kiểm tra κ (> 0,80 là rất tốt) | Không áp dụng | Đề xuất đo like/share | https://doi.org/10.2478/csj-2023-0005 | Toàn văn |
| 10 | Paekivi & Karjus (2026), preprint | TikTok (thương hiệu/tổ chức, Estonia) | 9.654 (30 tài khoản) | 77 biến trong 11 khối lý thuyết; *video format* gồm skit/comedy (27,9%), abstract or visual montage (19,2%), interview or Q&A (13,0%), performance/dance... (không tìm được danh sách đầy đủ) | Suy diễn từ nhiều khung lý thuyết ("theory ensemble"); **Gemini 2.5 Pro** gán toàn bộ | 3 sinh viên gán 100 video, 57 video có ≥ 2 người. Gộp chung: 68% đồng ý thô, κ 0,41. Khối "General: content" α 0,57, κ 0,43; "General: presenter" α 0,45, κ 0,38 | **Có**: audio source là biến nội dung duy nhất lặp lại ở cả 4 chỉ số engagement; "video format" có trong top 10 nhưng không có hệ số | https://arxiv.org/abs/2606.16053 | Toàn văn một phần |
| 11 | Pipal, Vogel & Wack (2026), preprint | TikTok (tin tức tiếng Đức) | 603 (mẫu kiểm tra; kho 8.623) | 7 khái niệm nội dung tin tức + 2 biến nghe nhìn: visual set-up (journalist-centric / live footage có yếu tố báo chí / live footage không có), music | Codebook có sẵn của bộ dữ liệu "News on TikTok" | Người-người: α 0,82-1,00 (pretest N = 51) | Không | https://arxiv.org/abs/2611.05181 | Toàn văn một phần |
| 12 | Ancis, Fire & Tarshish (2026), preprint | TikTok (16 creator) | 7.311 | 7 chủ đề và 7 chỉ báo giao tiếp do LLM sinh (danh sách chưa đọc được) | Pipeline: metadata + transcript + VLM mô tả frame → LLM | 2 chuyên gia với nhau κ 0,42 | Không | https://arxiv.org/abs/2610.33043 | Abstract |
| 13 | Zhu & Gligoric (2026), preprint (ghi là AACL 2026) | TikTok (Research API) | 900 | Chủ đề 18 lớp lấy từ hashtag (dance, food, gaming, makeup, travel...) | Nhãn tham chiếu là **hashtag của creator**, không phải người gán | Không áp dụng | Không | https://arxiv.org/abs/2610.00809 | Toàn văn một phần |
| 14 | Shin, Fu, Chaudhary & Singhal (2026), preprint | TikTok (thực phẩm) | 97.234 | Nhị phân fear / non-fear | Gemini 3 Flash zero-shot | Không rõ số người gán | **Có**: video fear có reach thấp hơn nhưng share/view cao hơn 1,7-2,1 lần | https://arxiv.org/abs/2610.33898 | Abstract |
| 15 | Cheng & Li (2024) | TikTok (tin tức) | 101.292 | Không phải taxonomy dạng; đo bằng máy: sentiment, shot nhìn ngôi thứ hai | CV + NLP tự động | Không có trong abstract | **Có**: sentiment âm và nhiều shot ngôi thứ hai đi kèm engagement cao hơn; loại tài khoản điều tiết | https://doi.org/10.1177/08944393231178603 | Abstract |
| 16 | Zulli & Zulli (2022) | TikTok | Không áp dụng | Lý thuyết "imitation publics": TikTok thúc đẩy bắt chước qua thiết kế (sound, template, duet) | Phân tích nền tảng | Không áp dụng | Không | https://doi.org/10.1177/1461444820983603 | Metadata (Crossref) |

---

## 3. Các trục phân loại thường gặp

Từ các bài trên, có thể tách ít nhất **5 trục**. Các bài thường trộn nhiều trục vào một biến "video type".

| Trục | Câu hỏi | Ví dụ nhãn trong tài liệu |
|---|---|---|
| **A. Hình thức sản xuất / trình bày** (format) | Video được làm như thế nào? | talking head / plain speaking / oral speech; demonstrating / "watch as I do this"; performing (dance, lip-sync, skit); compilation / montage / slideshow; greenscreen, duet, stitch; animated infographic (Li 2021; Zeng 2021; Christiansen 2025; Paekivi 2026) |
| **B. Chức năng / ý định / mục đích** (function, purpose) | Video làm ra để làm gì? | entertaining / educational / visually satisfying (Zeng 2021); information / **promotion (content promotion, advertising)** / humor / trends / personal (Vázquez-Herrero 2023) |
| **C. Thể loại truyền thông / meme** (communicative form, genre) | Video thuộc quy ước văn hoá nào? | comedic, documentary, communal, explanatory, interactive, meta (Schellewald 2021); challenge, cringe, duets (Ling 2022); music challenge (Vizcaíno-Verdú & Abidin 2022) |
| **D. Chủ thể** (subject) | Trong khung hình là ai/cái gì? | object / character (trẻ em, thú cưng) / scene / screen recording (Ling 2022); ensemble (Schellewald 2021) |
| **E. Chủ đề** (topic) | Video nói về gì? | ngành khoa học (Zeng 2021); 18 chủ đề hashtag (Zhu & Gligoric 2026) |

**Có ai tách rõ format với intent/genre không?**
- **Zeng và cộng sự (2021)**: tách rõ nhất. "Form" và "communicative function" là hai biến riêng, không loại trừ nhau, mỗi biến có κ riêng (0,82 và 0,79). Họ còn ghi nhận 51% video giáo dục đồng thời mang tính giải trí, tức hai trục độc lập.
- **Vázquez-Herrero và cộng sự (2023)**: tách "Purpose" khỏi "Language and format", và đặt quảng cáo sản phẩm vào trục Purpose.
- **Schellewald (2021)**: code riêng 5 biến hình thức (Edit có mức "montage of shots/clips"), sau đó suy ra 6 "communicative forms" ở mức thể loại. Tức là hình thức được dùng làm đầu vào cho thể loại, không thay thế thể loại.
- **Ling và cộng sự (2022)**: tách subject, scale, POV, style thành biến riêng, không dùng một nhãn "dạng video" duy nhất.
- **Li và cộng sự (2021)**: dùng **một biến trộn trục**. dance, oral speech, pictorial slideshow, animated infographic là hình thức; news, documentary là thể loại. Bộ nhãn này vẫn đạt α cao vì đây là video từ tài khoản chính thức, các loại khác nhau rõ.

---

## 4. Gán tự động bằng model so với người

| Bài | Model | Nhiệm vụ | Kết quả so với người | Ghi chú |
|---|---|---|---|---|
| Paekivi & Karjus (2026) | Gemini 2.5 Pro (video) | 77 biến cấu trúc, gồm video format | Gộp chung: LLM-người accuracy 0,43, macro-F1 0,39 trên 1.133 phép so; người-người κ 0,41 | Người gán là sinh viên không chuyên. Không có số riêng cho biến format |
| Ancis, Fire & Tarshish (2026) | VLM mô tả frame + LLM | 6 chỉ báo giao tiếp nhị phân | Framework-chuyên gia κ trung bình 0,40; chuyên gia-chuyên gia κ 0,42 | Model ngang mức người khi chính người cũng không thống nhất được |
| Pipal, Vogel & Wack (2026) | 6 model mở (Gemma 4 12B/E4B, Qwen3-Omni, Qwen2.5-Omni, Nemotron-3 Nano Omni, MiniCPM-o 4.5) | 7 khái niệm tin tức | Chỉ 12% trong 252 kết quả đạt α ≥ 0,667; chỉ 1 khái niệm có tổ hợp tốt nhất đạt mức người (pretest α 0,82-1,00). 6 model với nhau α 0,27-0,70 | Với 2 biến nghe nhìn (visual set-up, music), macro-F1 0,50-0,81 theo model; không có α riêng |
| Shin et al. (2026) | Gemini 3 Flash zero-shot | Nhị phân fear / non-fear | κ 0,81 với đồng thuận người | Chỉ 2 lớp, chỉ đọc abstract |
| Zhu & Gligoric (2026) | Gemini; GPT-4o-mini (lưới khung hình 2×8) | Chủ đề 18 lớp | Trên 100 video chung: Gemini κ 0,860; GPT-4o-mini κ 0,806 | Nhãn tham chiếu là hashtag, không phải người gán. Lưới 16 khung chọn theo chuyển cảnh đạt gần mức video đầy đủ với ~15% chi phí token |

**Nhận xét (Medium).**
- Chủ đề và nhãn nhị phân dễ (κ ~0,8). Biến cần diễn giải ý định hoặc cấu trúc trình bày khó hơn nhiều (κ ~0,4).
- Không tìm được bài nào báo κ model-người riêng cho biến "dạng video" với 5-11 nhóm. Số liệu của dự án (κ 0,45-0,48 cho 8 nhóm, 0,62 cho 5 nhóm) **không so trực tiếp được**, nhưng tương đương mức của các biến "trình bày/ý định" trong tài liệu.
- Pipal và cộng sự (2026) cho thấy hai model đồng ý với nhau không có nghĩa là đúng. Ở dự án, κ Sonnet-Haiku 0,77 cao hơn κ model-người 0,45-0,48, khớp với nhận định này: hai model có cùng thiên lệch (gán theo hình thức).

---

## 5. Đối chiếu với taxonomy của dự án

### 5.1. 11 nhãn chi tiết

| Nhãn dự án | Tương ứng trong tài liệu | Trục | Nhận xét |
|---|---|---|---|
| talking | talking head (Christiansen), plain speaking (Zeng), oral speech (Li), interview/Q&A (Paekivi) | A. Hình thức | Khớp tốt, là nhãn phổ biến nhất ở mọi bài |
| process | demonstrating (Zeng), "watch as I do this" (Christiansen), explanatory = montage quy trình (Schellewald), tutorial (Laor) | A. Hình thức | Khớp. Schellewald xếp tutorial/life hack vào explanatory, gần documentary |
| asmr | visually satisfying (Zeng, ở trục **chức năng**) | B. Chức năng / A | Tài liệu coi "thoả mãn thị giác" là chức năng, không phải hình thức → gộp asmr vào process theo hình thức là hợp lý |
| dance, lipsync, skit | performing (Zeng), dance/lip-sync (Laor), TikTok dance, acting (Li), enactment (Christiansen), skit/comedy (Paekivi) | A. Hình thức | Gộp thành "trình diễn" có tiền lệ trực tiếp (Zeng 2021) |
| montage | compilations (Christiansen), abstract or visual montage (Paekivi), pictorial slideshow (Li), Edit = montage of shots/clips (Schellewald) | A. Hình thức | Khớp. Lưu ý: tài liệu định nghĩa montage theo **cấu trúc dựng**, không theo việc **khớp nhạc** |
| transform (before/after/reveal) | Không có nhãn riêng trong các bài đã đọc | A hoặc C | Thiếu tiền lệ. Gần với "trend/challenge" (C) hoặc "montage" (A) |
| moment (thú cưng, trẻ em, bất ngờ) | Subject = character (cờ trẻ em/thú cưng) của Ling; documentary (Schellewald) | D. Chủ thể / C | Trộn chủ thể (thú cưng, trẻ em) với tính chất (bất ngờ, chân thật). Không phải hình thức |
| showcase (giới thiệu sản phẩm/dịch vụ/địa điểm) | Promotion: content promotion, advertising (product) (Vázquez-Herrero) | **B. Ý định** | Đúng như nghi ngờ: tài liệu xếp vào trục mục đích. Về hình thức, showcase có thể là talking, montage hoặc process. Điều này giải thích vì sao model hay gán showcase thành talking |
| other | other (Zeng, Li) | - | Bình thường |

**Thiếu so với tài liệu:**
- Không có trục chức năng/ý định riêng (giải trí, giáo dục/thông tin, quảng bá, cá nhân).
- Không có nhãn cho hình thức dựa trên tính năng nền tảng: duet, stitch, greenscreen (Christiansen, Zeng, Ling). Đây là biến cờ dễ gán và đạt κ cao.
- Không có nhãn "challenge/trend" (Ling, Laor, Vizcaíno-Verdú & Abidin). Dù vậy, việc dùng sound/trend có thể đo gián tiếp qua audio (Schellewald có code "original sound / reused sound / song"; Paekivi thấy audio source là biến lặp lại ở cả 4 chỉ số engagement).

### 5.2. 5 nhóm đề xuất

| Nhóm đề xuất | Đánh giá |
|---|---|
| **nói** (talking + showcase) | Hợp lý **nếu** trục là hình thức, nhưng chỉ đúng với showcase dạng nói. Showcase dạng montage hoặc thao tác sẽ bị xếp sai. Nên gán showcase theo hình thức thực tế, và giữ "quảng bá" thành trục ý định riêng |
| **thao tác** (process + asmr) | Khớp "demonstrating" (Zeng). Hợp lý |
| **dựng nhạc** (montage + transform) | Montage có tiền lệ. Transform chưa có tiền lệ. Rủi ro: nhóm này là nhóm của giả thuyết beat-cut, nếu transform phần lớn không dựng theo nhạc thì nhóm sẽ bị pha loãng. Cần kiểm tra trên dữ liệu (tỷ lệ video transform có ≥ 3 cắt và có nhạc) |
| **trình diễn** (dance + skit + lipsync) | Có tiền lệ trực tiếp (Zeng 2021, "performing") |
| **khoảnh khắc thật** (moment + other) | Yếu nhất về khái niệm: gộp một trục chủ thể (moment) với nhóm còn lại (other). Tài liệu không có nhóm tương ứng |

---

## 6. Khuyến nghị cho dự án

1. **Tách hai trục khi gán và khi phân tích.** **(High)**
   - *Hình thức* (5 nhóm): nói / thao tác / dựng / trình diễn / khác.
   - *Ý định*: quảng bá-thương mại / thông tin-giáo dục / giải trí / cá nhân-đời thường.

   "showcase" chuyển sang trục ý định (= quảng bá). Mỗi video showcase vẫn được gán thêm một nhãn hình thức. Căn cứ: Zeng và cộng sự (2021), Vázquez-Herrero và cộng sự (2023). Cách này cũng xử lý được lỗi lệch lớn nhất (showcase → talking), vì đó là lỗi trộn trục, không phải lỗi của model.
2. **Biến điều tiết cho giả thuyết A-V nên là trục hình thức, không phải ý định.** Giả thuyết beat-cut nói về cách dựng. Nên định nghĩa nhóm "dựng nhạc" theo tiêu chí quan sát được (có nhạc + ≥ 3 cắt + cấu trúc montage), tương tự biến Edit của Schellewald. Có thể kết hợp nhãn tay với đặc trưng tự động đã có (`has_cuts`, tỷ lệ nhạc). **(Medium-High)**
3. **Xử lý transform theo dữ liệu, không theo tên.** Trước khi gộp transform vào "dựng nhạc", kiểm tra trong 11 video transform có bao nhiêu video có nhạc và ≥ 3 cắt. Nếu ít, xếp video transform theo hình thức thực tế. **(Medium)**
4. **Tách "moment" thành cờ chủ thể** (có trẻ em / thú cưng / khoảnh khắc không dàn dựng), theo cách Ling và cộng sự (2022) code Subject. Không dùng làm một nhóm hình thức. Khi đó nhóm thứ 5 chỉ còn là "khác". **(Medium)**
5. **Bổ sung độ tin cậy người-người.** Mọi bài có số liệu đều code đôi 10-30% mẫu, với 2-4 người. Dự án hiện chỉ có một người gán, nên κ model-người chưa có mốc trần để so. **(High)**
   - Tối thiểu: lần gán lại 30 video đã lên lịch (từ 2026-12-09) để đo độ ổn định của chính người gán.
   - Tốt hơn: thêm một người gán thứ hai cho ~30 video, báo κ riêng cho trục hình thức và trục ý định.
6. **Sửa codebook theo vòng, có ghi lại.** Christiansen và cộng sự (2025) nâng α từ 0,592 lên 0,956 chỉ sau một vòng sửa tiêu chí. Nên ghi lại phiên bản hướng dẫn gán nhãn và báo κ theo từng phiên bản (sửa cả `annotation/labeling_guide.md` lẫn `app/annotate/guide.html`). **(Medium)**
7. **Cho model gán trục hình thức. Suy ra trục ý định bằng văn bản.** Nguồn văn bản gồm caption, hashtag, bio tài khoản nếu có, và ASR/OCR. Tài liệu cho thấy model kém ở biến cần suy ý định (κ ~0,4), còn với hình thức thì 5 nhóm của dự án đã đạt κ 0,62. **(Medium)**
8. **Thêm cờ tính năng nền tảng nếu có thể** (duet/stitch/greenscreen, original sound so với reused sound). Đây là biến rẻ, κ thường cao. Biến audio source từng lặp lại ở cả 4 chỉ số engagement trong một nghiên cứu (Paekivi và Karjus, 2026, preprint). **(Low-Medium)**
9. **Kỳ vọng hiệu ứng của dạng video lên engagement là nhỏ** sau khi kiểm soát follower (Ling và cộng sự, 2022; Li và cộng sự, 2021 chỉ thấy khác biệt ở share). Điều này ủng hộ việc dùng nhãn B (vượt kỳ vọng) và báo cáo theo hướng tương quan. Có thể ghi trong README rằng chưa tìm thấy nghiên cứu nào đo dạng video so với mức kỳ vọng theo quy mô tài khoản. **(Medium)**

---

## 7. Tài liệu tham khảo

- Ancis, J. R., Fire, M., & Tarshish, O. (2026). *A multimodal framework for measuring creator communication on short-form video* [Preprint]. arXiv. https://arxiv.org/abs/2610.33043. **Abstract.**
- Cheng, Z., & Li, Y. (2024). Like, comment, and share on TikTok: Exploring the effect of sentiment and second-person view on the user engagement with TikTok news videos. *Social Science Computer Review, 42*(1), 201-223. https://doi.org/10.1177/08944393231178603. **Abstract (Crossref).**
- Christiansen, A., Craythorne, S.-L., Crawford, P., Larkin, M., Gohil, A., Strutt, S., & Page, R. (2025). Multimodal analysis of stories told by mental health influencers on TikTok. *Health Expectations, 28*(3), e70226. https://doi.org/10.1111/hex.70226. **Toàn văn (PMC12021991).**
- Grzenkowicz, M., & Wildfeuer, J. (2025). Addressing TikTok's multimodal complexity: A multi-level annotation scheme for the audio-visual design of short video content. *Digital Scholarship in the Humanities, 40*(4), 1143-1166. https://doi.org/10.1093/llc/fqaf047. **Toàn văn một phần.**
- Laor, T., & Galily, Y. (2025). From hashtags to fame: Content strategies of Generation Z TikTok influencers in Israel. *Information, 16*(11), 953. https://doi.org/10.3390/info16110953. **Toàn văn.**
- Li, Y., Guan, M., Hammond, P., & Berrey, L. E. (2021). Communicating COVID-19 information on TikTok: A content analysis of TikTok videos from official accounts featured in the COVID-19 information hub. *Health Education Research, 36*(3), 261-271. https://doi.org/10.1093/her/cyab010. **Toàn văn.**
- Ling, C., Blackburn, J., De Cristofaro, E., & Stringhini, G. (2022). Slapping cats, bopping heads, and Oreo shakes: Understanding indicators of virality in TikTok short videos. In *Proceedings of the 14th ACM Web Science Conference 2022 (WebSci '22)* (pp. 164-173). ACM. https://doi.org/10.1145/3501247.3531551. Bản arXiv: https://arxiv.org/abs/2111.02452. **Toàn văn (bản arXiv).**
- Paekivi, S., & Karjus, A. (2026). *Modeling engagement with brand and organizational TikTok videos using machine-assisted theory-ensemble annotation* [Preprint]. arXiv. https://arxiv.org/abs/2606.16053. **Toàn văn một phần.**
- Pipal, C., Vogel, E.-M., & Wack, M. (2026). *What does the model see? Representation validity in multimodal LLM-based video analysis* [Preprint]. arXiv. https://arxiv.org/abs/2611.05181. **Toàn văn một phần.**
- Schellewald, A. (2021). Communicative forms on TikTok: Perspectives from digital ethnography. *International Journal of Communication, 15*, 1437-1457. https://ijoc.org/index.php/ijoc/article/view/16414. **Toàn văn.**
- Shin, H., Fu, H., Chaudhary, D., & Singhal, M. (2026). *Fear doesn't go viral, it lingers: Spread, affect, and discourse of food-fear content on TikTok* [Preprint]. arXiv. https://arxiv.org/abs/2610.33898. **Abstract.**
- Vázquez-Herrero, J., Negreira-Rey, M.-C., & Klug, D. (2023). Key concepts and research methods to analyze TikTok journalism. *Cultural Science Journal, 15*(1). https://doi.org/10.2478/csj-2023-0005. **Toàn văn.**
- Vizcaíno-Verdú, A., & Abidin, C. (2022). Music challenge memes on TikTok: Understanding in-group storytelling videos. *International Journal of Communication, 16*, 883-908. https://ijoc.org/index.php/ijoc/article/view/18141. **Abstract** (số trang lấy từ header PDF trong kết quả tìm kiếm, chưa mở PDF).
- Zeng, J., Schäfer, M. S., & Allgaier, J. (2021). Reposting "till Albert Einstein is TikTok famous": The memetic construction of science on TikTok. *International Journal of Communication, 15*, 3216-3247. https://ijoc.org/index.php/ijoc/article/download/14547/3497. **Toàn văn.**
- Zhu, Z., & Gligoric, K. (2026). *Paying for too many tokens? Valid and cost-efficient multimodal LLM annotation with simple heuristics* [Preprint]. arXiv. https://arxiv.org/abs/2610.00809. **Toàn văn một phần.**
- Zulli, D., & Zulli, D. J. (2022). Extending the Internet meme: Conceptualizing technological mimesis and imitation publics on the TikTok platform. *New Media & Society, 24*(8), 1872-1890. https://doi.org/10.1177/1461444820983603. **Metadata (Crossref), chỉ dùng làm bối cảnh.**

**Đã cân nhắc nhưng không đưa vào bảng:**
- Vázquez-Herrero, Negreira-Rey & López-García (2020/2022), "Let's dance the news!", *Journalism*, DOI 10.1177/1464884920969092: không mở được toàn văn (CORE trả 403), nên không dùng nội dung.
- Redi et al. (2014), "6 Seconds of Sound and Vision", CVPR: nói về "sáng tạo" của video Vine, không phải taxonomy dạng.
- Hase, Boczek & Scharkow (2023), *Digital Journalism*: Crossref không có abstract, chưa đọc.
